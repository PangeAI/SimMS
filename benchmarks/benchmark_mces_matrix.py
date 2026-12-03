# SPDX-License-Identifier: MIT
"""Measure the public MCES API on trusted, prepared graph axes and a structured NumPy oracle.

taskset -c 0,2,4,6,8,10,12,14 python benchmarks/benchmark_mces_matrix.py \
    /tmp/bench-mces-1m/axes.pkl /tmp/bench-mces-1m/cpu-full.npy --backend cuda
"""
import argparse
import json
import pickle
from statistics import median
from time import perf_counter

import numpy as np

from simms.similarity import CudaMyopicMCES


def benchmark(left, right, oracle, backend, repeats, dense):
    scorer = CudaMyopicMCES(backend=backend)
    result = {"backend": backend, "shape": list(oracle.shape)}
    expected = np.flatnonzero(oracle["exact"])
    for mode in (("sparse", "dense") if dense else ("sparse",)):
        times = []
        for trial in range(repeats + 1):
            start = perf_counter()
            if mode == "sparse":
                scores = scorer.sparse_matrix(left, right, exact_only=True, progress_bar=False)
            else:
                scores = scorer.matrix(left, right, array_type="numpy", progress_bar=False)
            elapsed = perf_counter() - start
            if trial:
                times.append(elapsed)
            if mode == "sparse":
                coo = scores.to_coo("score")
                keys = coo.row * len(right) + coo.col
                flags = scores.to_coo("exact")
                np.testing.assert_array_equal(np.sort(keys), expected)
                np.testing.assert_array_equal(flags.data, np.ones(len(keys), bool))
                np.testing.assert_array_equal(coo.data, oracle["score"].ravel()[keys])
                result["exact_hits"] = len(keys)
            else:
                for field in oracle.dtype.names:
                    np.testing.assert_equal(scores[field], oracle[field])
        result[mode] = {"seconds": times, "median_seconds": median(times)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axes", type=argparse.FileType("rb"))
    parser.add_argument("reference")
    parser.add_argument("--backend", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(benchmark(*pickle.load(args.axes), np.load(args.reference),
                               args.backend, args.repeats, args.dense), indent=2))
