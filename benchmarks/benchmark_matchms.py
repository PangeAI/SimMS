"""Benchmark matchms 1.0.0 matrix calls on two disjoint, file-order slices of real spectra.

Install simms-gpu with its fingerprints extra, and nvidia-ml-py for VRAM sampling.
Run from the repository root with .venv/bin/python benchmarks/benchmark_matchms.py.
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import threading
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pynvml
import torch
from matchms import Fingerprints
from matchms import similarity as cpu
from matchms.importing import load_from_mgf
from numba import cuda
from rdkit import Chem, rdBase
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from threadpoolctl import threadpool_info

from simms import PeakArrays
from simms import similarity as gpu
from simms.utils import download


def measure(call):
    start = perf_counter()
    result = call()
    return result, perf_counter() - start


def measure_gpu(call):
    # Warm the actual shape, including data-dependent CUDA kernel specializations.
    call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    handle = pynvml.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(0).uuid))
    peak = 0
    stop = threading.Event()

    def sample():
        nonlocal peak
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if process.pid == os.getpid():
                peak = max(peak, process.usedGpuMemory)

    def monitor():
        while not stop.wait(0.005):
            sample()

    sample()
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        start = perf_counter()
        result = call()
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        sample()
    finally:
        stop.set()
        thread.join()
    if not 0 < peak <= torch.cuda.get_device_properties(0).total_memory:
        raise RuntimeError("Process VRAM measurement unavailable")
    return result, dict(
        gpu_s=seconds,
        process_peak_mib=peak / 2**20,
        torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


def fingerprint_inputs(spectra, n):
    """Use real distinct structures. Many GNPS records lack an InChIKey."""
    unique = {}
    with rdBase.BlockLogs():
        for s in spectra:
            smiles, inchi = s.get("smiles"), s.get("inchi")
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None and inchi:
                mol = Chem.MolFromInchi(inchi)
            if mol is None or not mol.GetNumAtoms():
                continue
            key = Chem.MolToInchiKey(mol)
            if key and key not in unique:
                unique[key] = s.clone().set("inchikey", key).set("smiles", Chem.MolToSmiles(mol))
            if len(unique) == 2 * n:
                break
    n = min(n, len(unique) // 2)
    if n == 0:
        raise ValueError("Need at least two distinct molecular structures")
    rows = list(unique.values())
    gen = GetMorganGenerator(radius=2, fpSize=2048)

    def encode(rows):
        fp = Fingerprints(gen)
        fp.compute_fingerprints(rows)
        assert fp.fingerprint_count == len(rows)
        return fp

    return encode(rows[:n]), encode(rows[n : 2 * n]), encode(rows[:1])


def matrix(method, left, right):
    if isinstance(left, Fingerprints):
        return method.matrix(fingerprints_1=left, fingerprints_2=right, progress_bar=False)
    return method.matrix(left, right, progress_bar=False)


def compare(name, cpu_method, gpu_method, left, right, warm, flash=None):
    matrix(cpu_method, warm, warm)
    expected, seconds = measure(lambda: matrix(cpu_method, left, right))
    actual, stats = measure_gpu(lambda: matrix(gpu_method, left, right))
    assert actual.shape == expected.shape and actual.score_fields == expected.score_fields
    diff = np.abs(actual.to_array("score") - expected.to_array("score"))
    matches = None
    if "matches" in expected.score_fields:
        matches = int(np.count_nonzero(actual.to_array("matches") != expected.to_array("matches")))
    row = dict(
        case=name,
        shape=actual.shape,
        cpu_s=seconds,
        **stats,
        speedup=seconds / stats["gpu_s"],
        max_abs_diff=float(diff.max()),
        match_mismatches=matches,
    )
    if flash is not None:
        matrix(flash, left, right)
        _, row["flash_cpu_s"] = measure(lambda: matrix(flash, left, right))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mgf", type=Path, help="Alternative real MGF, e.g. tests/data/pesticides.mgf")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--demo-rows", type=int, default=4096)
    parser.add_argument("--demo-cols", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/rtx4060.json"))
    args = parser.parse_args()
    if min(args.size, args.demo_rows, args.demo_cols) < 1:
        parser.error("all sizes must be positive")
    if cuda.config.ENABLE_CUDASIM or not torch.cuda.is_available() or not cuda.is_available():
        raise RuntimeError("Real CUDA is required")
    pynvml.nvmlInit()
    logging.getLogger("matchms").setLevel(logging.ERROR)
    path = args.mgf or Path(download("GNPS-random-10k.mgf"))
    rows = [
        s
        for s in load_from_mgf(path)
        if len(s.peaks) and np.isfinite(s.get("precursor_mz") or 0) and (s.get("precursor_mz") or 0) > 0
    ]
    n = min(args.size, len(rows) // 2)
    if n == 0:
        raise ValueError("Need at least two eligible spectra")
    left, right = rows[:n], rows[n : 2 * n]
    host = Path("/proc/cpuinfo").read_text().split("model name", 1)[1].splitlines()[0].strip(": \t")
    report = dict(
        dataset=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        eligible=len(rows),
        python=platform.python_version(),
        cpu=host,
        cuda=torch.version.cuda,
        driver=pynvml.nvmlSystemGetDriverVersion(),
        gpu=torch.cuda.get_device_name(),
        cpu_affinity=len(os.sched_getaffinity(0)),
        packages={
            p: version(p)
            for p in (
                "simms-gpu",
                "matchms",
                "numpy",
                "torch",
                "numba",
                "numba-cuda",
                "chemap",
                "rdkit",
                "nvidia-ml-py",
            )
        },
        threadpools=[(p["internal_api"], p["num_threads"]) for p in threadpool_info()],
        rows=[],
    )
    cases = [
        ("CosineGreedy", {}, {}, cpu.CosineFlash()),
        ("CosineGreedy", {"tolerance": 0.5}, {}, cpu.CosineFlash(tolerance=0.5)),
        ("CosineGreedy", {"tolerance": 0.5, "mz_power": 1.0}, {}, None),
        ("ModifiedCosineGreedy", {}, {}, None),
        ("NeutralLossesCosine", {}, {}, None),
        ("EntropyGreedy", {"matching_mode": "fragment"}, {}, cpu.EntropyFlash()),
        ("EntropyGreedy", {"matching_mode": "hybrid"}, {}, cpu.EntropyFlash(matching_mode="hybrid")),
        ("CosineLinear", {}, {}, None),
        ("ModifiedCosineLinear", {}, {}, None),
        ("BinnedEmbeddingSimilarity", {}, {"precision": "float64"}, None),
        ("BinnedEmbeddingSimilarity", {}, {"precision": "float32"}, None),
        ("FingerprintSimilarity", {"similarity_measure": "tanimoto"}, {}, None),
        ("FingerprintSimilarity", {"similarity_measure": "cosine"}, {}, None),
    ]
    fingerprints = fingerprint_inputs(rows, n)
    for method, params, gpu_params, flash in cases:
        label = " ".join([method, *(f"{k}={v}" for k, v in (params | gpu_params).items())])
        print(label, flush=True)
        inputs = fingerprints if method == "FingerprintSimilarity" else (left, right, left[:2])
        if method == "FingerprintSimilarity":
            params = dict(params, fingerprint_generator=None)
        result = compare(
            label,
            getattr(cpu, method)(**params),
            getattr(gpu, "Cuda" + method)(**params, **gpu_params, batch_size=256),
            *inputs,
            flash,
        )
        allowance = (
            1e-6 if (gpu_params.get("precision") == "float32" or method == "FingerprintSimilarity") else 1e-12
        )
        if result["match_mismatches"] or not result["max_abs_diff"] <= allowance:
            raise AssertionError(f"Parity failed: {result}")
        report["rows"].append(result)
        print(json.dumps(result), flush=True)

    nr = min(args.demo_rows, len(rows) - 1)
    nc = min(args.demo_cols, len(rows) - nr)
    refs = PeakArrays.from_spectra(rows[:nr], require_precursor=True)
    queries = PeakArrays.from_spectra(rows[nr : nr + nc], require_precursor=True)
    sim = gpu.CudaCosineGreedy(batch_size=256)
    tensor, stats = measure_gpu(lambda: sim.matrix(refs, queries, array_type="torch", progress_bar=False))
    assert tensor.is_cuda and tensor.shape == (2, nr, nc)
    check = cpu.CosineGreedy().pair(rows[0], rows[nr])
    np.testing.assert_allclose(tensor[:, 0, 0].cpu(), [check["score"], check["matches"]], atol=1e-12)
    report["torch_demo"] = dict(shape=list(tensor.shape), pairs_per_s=nr * nc / stats["gpu_s"], **stats)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["torch_demo"])


if __name__ == "__main__":
    main()
