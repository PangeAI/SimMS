# SPDX-License-Identifier: MIT
"""Run with python -m benchmarks.benchmark_transitive_alignment [--mgf FILE] [--size N].

Independent CPU reference: matchms direct matrix, NetworkX shortest paths and
Python peak correspondences. Both timed pipelines start from Spectrum objects
and return paths and evidence. File I/O and compilation are outside warm timings.
"""

import argparse
import json
import logging
from itertools import islice, pairwise
from operator import attrgetter
from time import perf_counter

import networkx as nx
import numpy as np
import torch
from matchms.importing import load_from_mgf
from matchms.similarity import ModifiedCosineGreedy
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from numba import cuda

from simms import PeakArrays
from simms.similarity import CudaTransitiveAlignment, TransitiveAlignmentResult
from simms.similarity.CudaTransitiveAlignment import AlignmentEdge
from simms.utils import download


def cpu_reference(
    spectra, min_direct_score=0.7, min_direct_matches=6, min_transitive_score=0.0, max_hops=None
):
    direct = ModifiedCosineGreedy().matrix(spectra, progress_bar=False)
    scores, counts = direct.to_array("score"), direct.to_array("matches")
    peaks = PeakArrays.from_spectra(spectra, True, True, -1.6, 0.01)
    rows = [np.column_stack((peaks.mz[i, :n], peaks.intensities[i, :n])) for i, n in enumerate(peaks.lengths)]

    def assign(u, v, bridges=()):
        candidates = [(a, b, rows[u][a, 1] * rows[v][b, 1]) for a, b in sorted(bridges)]
        delta = peaks.precursor_mz[u] - peaks.precursor_mz[v]
        for shift in [0.0, delta] if abs(delta) > 0.01 else [0.0]:
            pairs = collect_peak_pairs(rows[u], rows[v], 0.01, shift)
            if pairs is not None:
                candidates.extend(pairs)
        if not candidates:
            return 0.0, ()
        candidates = np.asarray(candidates)
        candidates = candidates[np.argsort(candidates[:, 2], kind="stable")[::-1]]
        score, count = score_best_matches(candidates, rows[u], rows[v])
        available_left, available_right = set(range(len(rows[u]))), set(range(len(rows[v])))
        chosen = []
        for a, b, _ in candidates:
            if a in available_left and b in available_right:
                chosen.append((int(a), int(b)))
                available_left.remove(a)
                available_right.remove(b)
        assert len(chosen) == count
        return score, tuple(sorted(chosen))

    graph = nx.Graph()
    maps = {}
    result = TransitiveAlignmentResult(len(spectra), [], [], {}, {})
    for i, j in zip(*np.nonzero(np.triu((scores >= min_direct_score) & (counts >= min_direct_matches), 1))):
        u, v = int(i), int(j)
        graph.add_edge(u, v, weight=scores[u, v])
        result.direct_edges.append(AlignmentEdge(u, v, float(scores[u, v]), int(counts[u, v]), 1))
        _, pairs = assign(u, v)
        result.peak_pairs[u, v] = pairs
        maps[u, v], maps[v, u] = dict(pairs), {b: a for a, b in pairs}

    for u in graph:
        for v, hops in nx.single_source_shortest_path_length(graph, u, cutoff=max_hops).items():
            if u >= v or hops < 2:
                continue

            def rank(path):
                return (-sum(graph[a][b]["weight"] for a, b in pairwise(path)), tuple(reversed(path)))

            path = tuple(min(nx.all_shortest_paths(graph, u, v), key=rank))
            result.paths[u, v] = path
            composed = maps[path[:2]].copy()
            for a, b in pairwise(path[1:]):
                forward = maps[a, b]
                composed = {p: forward[q] for p, q in composed.items() if q in forward}
            if composed:
                score, pairs = assign(u, v, composed.items())
                if pairs and score >= min_transitive_score:
                    result.transitive_edges.append(AlignmentEdge(u, v, score, len(pairs), hops))
                    result.peak_pairs[u, v] = pairs
    return result


def assert_parity(cpu, gpu):
    assert cpu.n_spectra == gpu.n_spectra
    assert cpu.paths == gpu.paths
    assert cpu.peak_pairs == gpu.peak_pairs
    for a, b in ((cpu.direct_edges, gpu.direct_edges), (cpu.transitive_edges, gpu.transitive_edges)):
        by_coord = attrgetter("row", "col")
        assert sorted(a, key=by_coord) == sorted(b, key=by_coord)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mgf")
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    if cuda.config.ENABLE_CUDASIM or not torch.cuda.is_available():
        raise RuntimeError("Real CUDA required for this benchmark")
    logging.getLogger("matchms").setLevel(logging.ERROR)
    rows = list(
        islice(
            (
                s
                for s in load_from_mgf(args.mgf or download("GNPS-random-10k.mgf"))
                if len(s.peaks)
                and np.isfinite(s.get("precursor_mz") or 0)
                and (s.get("precursor_mz") or 0) > 0
            ),
            args.size,
        )
    )
    method = CudaTransitiveAlignment()

    def gpu_run():
        result = method.align(rows, return_peak_pairs=True)
        torch.cuda.synchronize()
        return result

    def measure(f):
        start = perf_counter()
        result = f()
        return result, perf_counter() - start

    _, cold_gpu_s = measure(gpu_run)
    actual, gpu_s = measure(gpu_run)
    _, cold_cpu_s = measure(lambda: cpu_reference(rows))
    expected, cpu_s = measure(lambda: cpu_reference(rows))
    assert_parity(expected, actual)
    # Distinguish newly connected nodes from increases over their original
    # endpoint cosine. These diagnostic pair calls are outside both timings.
    direct = ModifiedCosineGreedy()
    endpoint_scores = [direct.pair(rows[e.row], rows[e.col])["score"].item() for e in actual.transitive_edges]
    print(
        json.dumps(
            {
                "spectra": len(rows),
                "gpu": torch.cuda.get_device_name(),
                "direct_edges": len(actual.direct_edges),
                "reachable_non_edges": len(actual.paths),
                "new_transitive_edges": len(actual.transitive_edges),
                "new_edges_with_zero_direct_score": endpoint_scores.count(0.0),
                "new_edges_with_increased_score": sum(
                    e.score > before for e, before in zip(actual.transitive_edges, endpoint_scores)
                ),
                "exact_parity": True,
                "cold_gpu_s": cold_gpu_s,
                "cold_cpu_s": cold_cpu_s,
                "warm_gpu_s": gpu_s,
                "warm_cpu_s": cpu_s,
                "warm_speedup": cpu_s / gpu_s,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
