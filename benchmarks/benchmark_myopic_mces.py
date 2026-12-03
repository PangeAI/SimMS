# SPDX-License-Identifier: MIT
"""RTX benchmark. Run from the repository root, e.g. on the i9-14900HX:

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0 \
  taskset -c 0,2,4,6,8,10,12,14 .venv/bin/python benchmarks/benchmark_myopic_mces.py

The isolated oracle needs myopic-mces[cpp] and highspy. Input files are the
SimMS GNPS-random-10k and pesticides sample MGFs in data/downloads. Each panel
contains distinct unordered pairs. Both panels are checked at both thresholds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


DRUGS = [
    "CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O",  # aspirin, salicylic acid
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "NC(CO)C(=O)O", "CC(O)C(N)C(=O)O",  # serine, threonine
]


def panels():
    from myopic_mces.filter_MCES import mf

    rng = random.Random(4060)
    RDLogger.DisableLog("rdApp.*")
    sources = {}
    for name in ("pesticides", "GNPS-random-10k", "drugs"):
        entries = DRUGS
        if name != "drugs":
            lines = Path(f"data/downloads/{name}.mgf").read_text().splitlines()
            entries = [line.partition("=")[2] for line in lines if line.upper().startswith("SMILES=")]
        for s in sorted(set(entries)):
            mol = Chem.MolFromSmiles(s)
            if mol and 4 <= mol.GetNumAtoms() <= 25 and mol.GetNumBonds():
                sources.setdefault(Chem.MolToSmiles(mol), name)
    smiles = sorted(sources)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    fp = GetMorganGenerator(radius=2, fpSize=1024)
    fps = [fp.GetFingerprint(m) for m in mols]
    analogues = [(smiles.index(Chem.MolToSmiles(Chem.MolFromSmiles(a))),
                  smiles.index(Chem.MolToSmiles(Chem.MolFromSmiles(b))))
                 for a, b in zip(DRUGS[::2], DRUGS[1::2])]
    seen = {tuple(sorted(pair)) for pair in analogues}
    anchors = [i for i, m in enumerate(mols) if 10 <= m.GetNumAtoms() <= 25]
    rng.shuffle(anchors)
    for i in anchors:
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        for j in np.argsort(sims)[::-1]:
            pair = tuple(sorted((i, int(j))))
            if i != j and pair not in seen and 0 < mf.filter2(mols[i], mols[j]) <= 10:
                analogues.append(pair)
                seen.add(pair)
                break
        if len(analogues) == 120:
            break
    assert len(analogues) == 120
    # Bound the mixed-panel size range so unrestricted oracle ILPs are tractable.
    small = [i for i, m in enumerate(mols) if 4 <= m.GetNumAtoms() <= 13]
    mixed = []
    while len(mixed) < 1000:
        pair = tuple(sorted(rng.sample(small, 2)))
        if pair not in seen:
            seen.add(pair)
            mixed.append(pair)
    used = sorted(set(i for pair in analogues + mixed for i in pair))
    remap = {v: i for i, v in enumerate(used)}
    return dict(smiles=[smiles[i] for i in used], sources=[sources[smiles[i]] for i in used],
                panels={k: [[remap[i], remap[j]] for i, j in pairs]
                        for k, pairs in (("survivors", analogues), ("mixed", mixed))})


def oracle_init(smiles):
    global oracle_mols
    oracle_mols = [Chem.MolFromSmiles(s) for s in smiles]


def oracle_pair(args):
    from myopic_mces.myopic_mces import MCES

    (i, j), solver, threshold = args
    _, score, _, mode = MCES(oracle_mols[i], oracle_mols[j], threshold=threshold, solver=solver,
                             solver_options={"threads": 1, "msg": False, "gapRel": 0})
    return score, mode == 1


def oracle(path):
    data = panels()
    from myopic_mces.filter_MCES import mf

    molecules = [Chem.MolFromSmiles(s) for s in data["smiles"]]
    data["bounds"] = {name: [[mf.filter1(molecules[i], molecules[j]), mf.filter2(molecules[i], molecules[j])]
                             for i, j in pairs] for name, pairs in data["panels"].items()}
    result = {}
    configs = [(n, solver, threshold) for threshold in (10, -1)
               for solver in ("HiGHS", "COIN_CMD") for n in (1, 8)]
    for workers, solver, threshold in configs:
        key = f"{solver}/{workers}/{threshold}"
        result[key] = {}
        with ProcessPoolExecutor(workers, initializer=oracle_init, initargs=(data["smiles"],)) as pool:
            list(pool.map(oracle_pair, [((0, 1), solver, 10)] * workers))
            for panel, pairs in data["panels"].items():
                start = perf_counter()
                values = list(pool.map(oracle_pair, [(p, solver, threshold) for p in pairs], chunksize=4))
                result[key][panel] = dict(seconds=perf_counter() - start, values=values)
                print(key, panel, result[key][panel]["seconds"], file=sys.stderr, flush=True)
    data.update(oracle=result, oracle_versions={p: version(p) for p in
                ("myopic-mces", "myopic-mces-cpp", "pulp", "highspy", "rdkit")})
    path.write_text(json.dumps(data))


def cpu_port():
    """Compile the very same bounds and search for CPU, with independent pair workspaces."""
    from numba import njit, prange
    from simms.similarity import CudaMyopicMCES
    from simms.similarity._mces_milp import solve_milp
    from simms.similarity._mces_search import _objective_bound, _specialize

    bounds, search, _, _ = _specialize(njit)
    objective_bound = njit(_objective_bound)

    @njit(parallel=True)
    def solve(meta, vertices, adjacency, neighbors, pairs, limit, frame_cap, atom_cap):
        n = len(pairs)
        lower, distance, frames = np.empty(n, np.int32), np.empty(n, np.int32), np.zeros(n, np.int64)
        for k in prange(n):
            i, j = pairs[k]
            a = vertices[meta[i, 0]:meta[i + 1, 0]]
            b = vertices[meta[j, 0]:meta[j + 1, 0]]
            na = neighbors[meta[i, 2]:meta[i + 1, 2]]
            nb = neighbors[meta[j, 2]:meta[j + 1, 2]]
            width = max(len(a), len(b))
            cost = np.empty((width, width), np.int32)
            work = np.empty((7, width + 1), np.int32)
            seed = np.empty((3, width), np.int32)
            wa, wb = meta[i, 3], meta[j, 3]
            lower[k] = bounds(a, b, na, nb, wa + wb, limit, True, cost, work, seed[0], seed[1], seed[2])
            distance[k] = lower[k]
            if lower[k] <= limit:
                distance[k] = -1
                if width <= atom_cap:
                    goal = objective_bound(wa + wb, lower[k], meta[i, 4], meta[j, 4])
                    if goal > limit:
                        distance[k], frames[k] = goal, -1
                        continue
                    adj = adjacency[meta[j, 1]:meta[j + 1, 1]]
                    distance[k], frames[k] = search(a, b, na, nb, adj, wa, wb, goal, limit,
                                                    frame_cap, seed[0], seed[1], seed[2], work)
        return lower, distance, frames

    class Cpu(CudaMyopicMCES):
        _upload = staticmethod(tuple)

        def _solve(self, library, graphs, pairs, width, pool, maximum, only_exact, device_output):
            limit = np.inf if self.threshold is None else 2 * self.threshold
            lower, distance, frames = solve(*library, np.asarray(pairs, np.int32), limit,
                                            self.max_frames, self.max_gpu_atoms)
            exact = distance <= limit
            values = np.where(exact | (lower > limit), distance / 2, limit / 2)
            pending = np.flatnonzero(distance < 0)

            def fallback(k):
                i, j = pairs[k]
                return solve_milp(graphs[i], graphs[j], self.threshold)

            for k, result in zip(pending, pool.map(fallback, pending)):
                values[k], exact[k] = result
            if self.counts is not None:
                self.counts += np.array([np.count_nonzero(lower > limit),
                                         np.count_nonzero((lower <= limit) & (frames == 0)),
                                         np.count_nonzero((frames > 0) & (distance >= 0)),
                                         np.count_nonzero(frames == -1), len(pending)])
            return range(len(pairs)), values, exact

    return Cpu


def unpack(scores, pairs):
    values, flags = scores.to_coo("score"), scores.to_coo("exact")
    np.testing.assert_array_equal(flags.row, values.row)
    np.testing.assert_array_equal(flags.col, values.col)
    records = {(i, j): [v, bool(e)] for i, j, v, e in zip(values.row, values.col, values.data, flags.data)}
    return [records[tuple(pair)] for pair in pairs]


def mismatches(values, oracle):
    return sum(not np.isclose(x, y, rtol=0, atol=1e-7) or a != b for (x, a), (y, b) in zip(values, oracle, strict=True))


def verify_filters(graphs, pairs, expected):
    from numba import cuda
    from simms.similarity._mces_search import filter_kernel, pack

    indices = np.sort(graphs.index[np.asarray(pairs)], axis=1)
    meta, vertices, _, neighbors = pack(graphs.graphs)
    n, width = len(pairs), max(len(g.elements) for g in graphs.graphs)
    args = [cuda.to_device(arr) for arr in (meta, vertices, neighbors, indices)]
    scratch = [cuda.device_array(shape, np.int32) for shape in
               ((n, width, width), (n, 7, width + 1), (n, 3, width), n)]
    for column in (0, 1):
        # A limit of -1 forces even a zero filter1 to return in dynamic mode.
        filter_kernel[(n + 31) // 32, 32](*args, -1., bool(column), *scratch)
        actual = scratch[-1].copy_to_host() / 2
        np.testing.assert_array_equal(actual, np.array(expected)[:, column])
    seeds = scratch[2].copy_to_host()[:, 0]
    seed_certificates = 0
    for k, (i, j) in enumerate(indices):
        if actual[k] > 10:
            continue
        a, b = graphs.graphs[i], graphs.graphs[j]
        seed = seeds[k, :len(a.elements)]
        left = np.flatnonzero(seed >= 0)
        right = seed[left]
        overlap_twice = np.minimum(a.adjacency[np.ix_(left, left)],
                                   b.adjacency[np.ix_(right, right)]).sum(dtype=np.int64)
        distance = (a.weight + b.weight - overlap_twice) / 2
        seed_certificates += int(distance == actual[k])
    return {"checked_per_filter": n, "filter1_mismatches": 0, "filter2_mismatches": 0,
            "threshold_10_survivors": int(np.count_nonzero(actual <= 10)),
            "unmodified_assignment_certificates_at_10": seed_certificates}


def device_load():
    """Sample compute-only clients outside the timed region, excluding this process."""
    output = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], text=True)
    clients = []
    for line in output.splitlines():
        columns = line.split()
        if len(columns) >= 5 and columns[2] == "C" and int(columns[1]) != os.getpid():
            clients.append(int(columns[3]) if columns[3].isdigit() else None)
    return {"other_compute_clients": len(clients), "sampled_other_sm_percent": clients}


def benchmark(data, repeats):
    from numba import cuda, set_num_threads
    from simms import MolecularGraphs
    from simms.similarity import CudaMyopicMCES

    set_num_threads(8)
    cpu = cpu_port()
    start = perf_counter()
    graphs = MolecularGraphs.from_smiles(data["smiles"])
    preparation = perf_counter() - start
    result = dict(
        gpu=str(cuda.get_current_device().name),
        cpu=next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")),
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       text=True).strip(),
        cpu_affinity=sorted(os.sched_getaffinity(0)), numba_threads=8,
        versions={p: version(p) for p in ("simms-gpu", "numba-cuda", "numba", "numpy", "scipy", "rdkit")},
        oracle_versions=data["oracle_versions"], repeats=repeats, preparation_seconds=preparation,
        timing="Warm sparse_matrix on prepared MolecularGraphs, including graph packing, host/device transfers, "
               "fallback and Scores assembly. CPU graph solver uses identical JIT source and public batch path. "
               "Upstream uses MCES on cached RDKit molecules, native C++ filters, one solver thread per process. "
               "Pool startup and first call excluded. Speedups use medians of the recorded wall times. GPU lanes partition "
               "root choices and share a frame cap. CPU threads handle one complete pair at a time. "
               "Routing counts come from an untimed pass. Score tolerance is 1e-7 with exact flag equality.",
        sampling="Distinct unordered pairs. Analogue panel uses three named analogue pairs plus seeded "
                 "Tanimoto-neighbor selection with 0 < upstream filter2 <= 10. Mixed panel sampled without "
                 "replacement from molecules with 4-13 atoms to make unrestricted oracle testing practical.",
        panels={}, smiles=data["smiles"], sources=data["sources"],
    )
    for panel, pairs in data["panels"].items():
        rows, cols = np.array(pairs).T
        times = {}
        for key, entry in data["oracle"].items():
            actual = entry[panel]["values"]
            reference = data["oracle"]["HiGHS/8/" + key.split("/")[-1]][panel]["values"]
            samples = entry[panel].get("samples", [entry[panel]["seconds"]])
            times[key] = dict(seconds=float(np.median(samples)), samples=samples,
                              mismatches=mismatches(actual, reference))
        stats = dict(pairs=pairs, oracle=times, filters=verify_filters(graphs, pairs, data["bounds"][panel]))
        stats["filters"]["filter2_equals_optimum"] = sum(
            bool(np.isclose(f2, exact[0], rtol=0, atol=1e-7))
            for (_, f2), exact in zip(data["bounds"][panel], data["oracle"]["HiGHS/8/-1"][panel]["values"])
        )
        result["panels"][panel] = stats
        for threshold in (10, None):
            key = f"HiGHS/8/{threshold or -1}"
            oracle_values = data["oracle"][key][panel]["values"]
            run = stats["threshold_10" if threshold else "unrestricted"] = {}
            for name, cls in (("numba_cpu", cpu), ("cuda", CudaMyopicMCES)):
                scorer = cls(threshold=threshold, n_fallback_workers=8)
                scorer.counts = None
                latencies = []
                before = device_load()
                for trial in range(repeats + 1):
                    start = perf_counter()
                    scored = scorer.sparse_matrix(graphs, graphs, rows, cols, progress_bar=False)
                    elapsed = perf_counter() - start
                    if trial:
                        latencies.append(elapsed)
                    values = unpack(scored, pairs)
                    errors = mismatches(values, oracle_values)
                    if errors:
                        raise AssertionError(f"{name} {panel} threshold={threshold}: {errors} mismatches")
                run[name] = dict(seconds=latencies, median_seconds=float(np.median(latencies)),
                                 checked=len(values), mismatches=errors,
                                 load_before=before, load_after=device_load(),
                                 exact=sum(e for _, e in values),
                                 max_absolute_error=max(abs(a[0] - b[0]) for a, b in zip(values, oracle_values)))
                if name == "numba_cpu":
                    scorer.counts = np.zeros(5, np.int64)
                    scorer.sparse_matrix(graphs, graphs, rows, cols, progress_bar=False)
                    routes = ("filter_rejections", "map_certificates", "search_proofs",
                              "objective_bound_rejections", "fallbacks")
                    run[name]["routing"] = dict(zip(routes, scorer.counts.tolist()))
                else:
                    module = import_module("simms.similarity.CudaMyopicMCES")
                    with patch.object(module, "solve_milp", wraps=module.solve_milp) as fallback:
                        checked = scorer.sparse_matrix(graphs, graphs, rows, cols, progress_bar=False)
                        assert not mismatches(unpack(checked, pairs), oracle_values)
                    routing = run["numba_cpu"]["routing"].copy()
                    routing["search_proofs"] += routing["fallbacks"] - len(fallback.call_args_list)
                    routing["fallbacks"] = len(fallback.call_args_list)
                    run[name]["routing"] = routing
            gpu_time = run["cuda"]["median_seconds"]
            run["speedup"] = {"numba_cpu_8": run["numba_cpu"]["median_seconds"] / gpu_time,
                              **{k: v["seconds"] / gpu_time for k, v in times.items()
                                 if k.endswith("/" + str(threshold or -1))}}
            print(panel, threshold, run, flush=True)
        assert not any(item["mismatches"] for item in times.values())
    return result


def oracle_runs(paths):
    """Pool complete timing passes only after checking panel identity and solver outputs."""
    first, *rest = paths
    data = json.loads(first.read_text())
    for path in rest:
        other = json.loads(path.read_text())
        for field in ("panels", "smiles", "oracle_versions"):
            if data[field] != other[field]:
                raise ValueError(f"Incompatible oracle run in {path}: {field}")
        for key, panels_ in other["oracle"].items():
            for panel, sample in panels_.items():
                entry = data["oracle"][key][panel]
                if mismatches(sample["values"], entry["values"]):
                    raise ValueError(f"Oracle disagreement in {path}: {key} {panel}")
                entry.setdefault("samples", [entry["seconds"]]).append(sample["seconds"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-python", default="/tmp/mces-oracle/bin/python")
    parser.add_argument("--oracle-data", type=Path, action="append",
                        help="reuse oracle-worker JSON, repeat to aggregate timings on identical panels")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/myopic_mces_rtx4060.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        paths = args.oracle_data
        if paths is None:
            data_path = Path(tmp) / "oracle.json"
            subprocess.run([args.oracle_python, __file__, "--oracle-worker", str(data_path)], check=True)
            paths = [data_path]
        result = benchmark(oracle_runs(paths), args.repeats)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--oracle-worker"]:
        oracle(Path(sys.argv[2]))
    else:
        main()
