# SPDX-License-Identifier: MIT
"""Per-call workspaces and scheduling for the thresholded MCES pipeline."""
from contextlib import nullcontext

import numpy as np
from numba import cuda

from ._mces_milp import solve_milp
from ._mces_model import count_models, pack_models
from ._mces_pdhg import iterate, verify
from ._mces_search import cpu_screen, device_features, front, pack, screen_kernel, simulator_launch


class Engine:
    def __init__(self, graphs, scorer, fast, maximum):
        self.graphs = graphs
        self.lib, self.hist = pack(graphs)
        self.weights = np.ascontiguousarray(self.lib.meta[:-1, 3])
        self.scorer = scorer
        self.fast = fast
        threshold = scorer.threshold
        self.threshold = threshold
        if fast and maximum is not None and maximum < threshold:
            threshold = maximum
        largest = 2 * int(self.weights.max())
        self.limit = float(largest) if threshold is None or threshold >= largest / 2 else 2 * threshold
        self.gpu = scorer.device is not None
        # Bound resident screening storage even for chemically diverse libraries.
        self.device_hist = None
        if fast and self.gpu and self.hist.nbytes < (128 << 20):
            features, packed = device_features(self.hist)
            self.device_hist = cuda.to_device(self.weights), cuda.to_device(features), packed

    def screen(self, left, right):
        if self.device_hist is None:
            return cpu_screen(left, right, self.weights, self.hist, self.limit)
        keep = cuda.device_array(len(left), np.bool_)
        with simulator_launch if cuda.config.ENABLE_CUDASIM else nullcontext():
            screen_kernel[(len(left) + 127) // 128, 128](
                cuda.to_device(left), cuda.to_device(right), *self.device_hist, self.limit, keep)
        return keep.copy_to_host()

    def solve(self, left, right, pool):
        valid = (left >= 0) & (right >= 0)
        exact = valid & (left == right)
        scores = np.full(len(left), np.inf if self.threshold is None else self.threshold)
        scores[~valid] = np.nan
        scores[exact] = 0.
        ids = np.flatnonzero(valid & ~exact)
        if self.fast and len(ids):
            ids = ids[self.screen(left[ids], right[ids])]
        if not len(ids):
            return scores, exact
        a, b = left[ids], right[ids]
        states = np.empty((len(ids), 3), np.int64)
        batch = self.scorer.batch_size
        for start in range(0, len(ids), batch):
            chunk = slice(start, start + batch)
            states[chunk] = front(self.lib, a[chunk], b[chunk], self.limit,
                                  self.scorer.max_frames)
        rejected = states[:, 1] == -2
        if not self.fast:
            scores[ids[rejected]] = states[rejected, 0] / 2
        pending = np.flatnonzero((states[:, 1] == -1) & (states[:, 0] <= self.limit))
        tail = {}
        if len(pending):
            widths = np.diff(self.lib.meta[:, 0])
            on_cuda = self.gpu & (np.maximum(widths[a[pending]], widths[b[pending]]) <= self.scorer.max_gpu_atoms)
            for use_gpu in (True, False):
                group = pending[on_cuda == use_gpu]
                if len(group):
                    self.refine(a, b, states, group, tail, use_gpu)
        solved = (states[:, 1] >= 0) & (states[:, 1] <= self.limit)
        scores[ids[solved]] = states[solved, 1] / 2
        exact[ids[solved]] = True
        oversize = np.flatnonzero(states[:, 1] == -3)

        def fallback(k):
            args = tail.get(k, ())
            # Reduced costs were proved at this call's effective cutoff.
            score, flag = solve_milp(self.graphs[a[k]], self.graphs[b[k]], self.limit / 2, *args)
            return (score, True) if flag else (self.threshold, False)

        remaining = [*oversize, *tail]
        for k, (score, flag) in zip(remaining, pool.map(fallback, remaining)):
            scores[ids[k]], exact[ids[k]] = score, flag
        return scores, exact

    def refine(self, left, right, state, pending, tail, gpu):
        sizes = count_models(self.lib, left[pending], right[pending])
        order = np.argsort(sizes[:, 2], kind="stable")
        pending, sizes = pending[order], sizes[order]
        # Bound scratch by actual nonzeros. A single exceptionally large model
        # goes directly to host HiGHS. No device buffer is shared between calls.
        large = sizes[:, 2] > 4_000_000
        state[pending[large], 1] = -3
        pending, sizes = pending[~large], sizes[~large]
        for iterations in (96, 384, 768):
            if not len(pending):
                break
            sums = np.append(0, np.cumsum(sizes[:, 2]))
            start = 0
            while start < len(pending):
                end = min(start + self.scorer.batch_size,
                          np.searchsorted(sums, sums[start] + 4_000_000, side="right") - 1)
                keys = pending[start:end]
                a, b = left[keys], right[keys]
                model, offsets = pack_models(self.lib, a, b, sizes[start:end])
                x, y = iterate(model, offsets, iterations, gpu)
                values = state[keys]
                final = iterations == 768
                fix = verify(self.lib, a, b, model, offsets, sizes[start:end, 3], x, y, values,
                             self.limit, final)
                state[keys] = values
                if final:
                    for idx in np.flatnonzero(values[:, 1] == -1):
                        tail[keys[idx]] = (int(values[idx, 2]), fix[offsets[idx, 0]:offsets[idx + 1, 0]].copy())
                start = end
            keep = state[pending, 1] == -1
            pending, sizes = pending[keep], sizes[keep]
