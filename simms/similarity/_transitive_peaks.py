# SPDX-License-Identifier: MIT
"""Greedy peak evidence for retained edges and paths on the direct network."""

from functools import lru_cache
from math import sqrt

import numpy as np
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs
from numba import cuda, float32, float64, int32, uint8

from .CudaCosineGreedy import _scratch_size
from .spectrum_similarity_functions import _collect, _sift_down, peak_weights


@lru_cache(maxsize=32)
def _alignment_kernel(width, capacity, precision):
    real = float64 if precision == "float64" else float32

    @cuda.jit
    def kernel(
        mz,
        weights,
        norms,
        lengths,
        precursors,
        endpoints,
        tolerance,
        limit,
        starts,
        steps,
        maps,
        scores,
        counts,
        assignment,
    ):
        k = cuda.grid(1)
        if k >= len(endpoints):
            return
        u, v = endpoints[k]
        nr, nq = lengths[u], lengths[v]
        scores[k], counts[k] = 0, 0
        if nr > mz.shape[1] or nq > mz.shape[1]:
            counts[k] = -1
            return
        if norms[u] == 0 or norms[v] == 0:
            return

        left = cuda.local.array(capacity, int32)
        right = cuda.local.array(capacity, int32)
        order = cuda.local.array(capacity, int32)
        values = cuda.local.array(capacity, real)
        count = 0
        delta = precursors[u] - precursors[v]
        begin, end = starts[k], starts[k + 1]
        if begin < end:
            survived = False
            for a in range(nr):
                b = a
                for hop in range(begin, end):
                    b = maps[steps[hop] + b]
                    if b == -1:
                        break
                if b == -1:
                    continue
                survived = True
                low, high = float64(mz[u, a]) - tolerance, float64(mz[u, a]) + tolerance
                mass = float64(mz[v, b])
                if low <= mass <= high or (abs(delta) > tolerance and low <= mass + delta <= high):
                    continue  # The later endpoint candidate supplies its tie order.
                if count == limit:
                    counts[k] = -1
                    return
                left[count], right[count], order[count] = a, b, count
                values[count] = weights[u, a] * weights[v, b]
                count += 1
            if not survived:
                return

        bridge_count = count
        count = _collect(
            mz[u],
            weights[u],
            nr,
            mz[v],
            weights[v],
            nq,
            tolerance,
            0.0,
            count,
            limit,
            left,
            right,
            order,
            values,
            False,
        )
        if count >= 0 and abs(delta) > tolerance:
            unshifted_end = count
            count = _collect(
                mz[u],
                weights[u],
                nr,
                mz[v],
                weights[v],
                nq,
                tolerance,
                delta,
                count,
                limit,
                left,
                right,
                order,
                values,
                False,
            )
            if count > unshifted_end:
                # Keep the later (shifted) occurrence when both windows cover
                # the same pair. Heap priority still uses original candidate IDs.
                size = bridge_count
                for idx in range(bridge_count, count):
                    if idx < unshifted_end:
                        mass = float64(mz[u, left[idx]])
                        shifted = float64(mz[v, right[idx]]) + delta
                        if mass - tolerance <= shifted <= mass + tolerance:
                            continue
                    order[size] = idx
                    size += 1
                count = size
        if count < 0:
            counts[k] = -1
            return

        used = cuda.local.array(width, uint8)
        for b in range(nq):
            used[b] = 0
        for root in range(count // 2 - 1, -1, -1):
            _sift_down(order, values, root, count)
        total = real(0)
        while count:
            idx = order[0]
            a, b = left[idx], right[idx]
            if assignment[k, a] == -1 and not used[b]:
                assignment[k, a] = b
                used[b] = 1
                total += values[idx]
                counts[k] += 1
            count -= 1
            order[0] = order[count]
            _sift_down(order, values, 0, count)
        scores[k] = total / sqrt(norms[u] * norms[v])

    return kernel


def _recover(peaks, method, u, v, steps, maps):
    """Recover *both* evidence and score from uncapped, double precision rows."""

    def row(i):
        n = peaks.lengths[i]
        return np.column_stack((peaks.mz[i, :n], peaks.intensities[i, :n]))

    left, right = row(u), row(v)
    products = {}
    if len(steps):
        for a in range(len(left)):
            b = a
            for offset in steps:
                b = maps[offset + b]
                if b == -1:
                    break
            if b != -1:
                products[a, int(b)] = None
        if not products:
            return 0.0, ()

    delta = peaks.precursor_mz[u] - peaks.precursor_mz[v]
    shifts = (0.0, delta) if abs(delta) > method.tolerance else (0.0,)
    # Store the last occurrence, as in a reversed stable ascending product sort.
    for shift in shifts:
        pairs = collect_peak_pairs(
            left, right, method.tolerance, shift, method.mz_power, method.intensity_power
        )
        if pairs is not None:
            for a, b, _ in pairs:
                key = int(a), int(b)
                products.pop(key, None)
                products[key] = None
    if not products:
        return 0.0, ()

    def weighted(row):
        weights, norms = peak_weights(
            row[:, 0].reshape(1, -1),
            row[:, 1].reshape(1, -1),
            np.array([len(row)]),
            method.mz_power,
            method.intensity_power,
        )
        return weights[0], norms[0]

    w1, n1 = weighted(left)
    w2, n2 = weighted(right)
    if n1 == 0 or n2 == 0:
        return 0.0, ()
    used_left, used_right, selected = set(), set(), []
    total = 0.0
    ordered = sorted(products, key=lambda p: w1[p[0]] * w2[p[1]])
    for a, b in reversed(ordered):
        if a not in used_left and b not in used_right:
            used_left.add(a)
            used_right.add(b)
            selected.append((a, b))
            total += w1[a] * w2[b]
    return float(total / sqrt(n1 * n2)), tuple(sorted(selected))


class PeakAligner:
    """Upload spectra once. Each path step addresses a ragged directed map by offset."""

    def __init__(self, peaks, method):
        self.peaks, self.method = peaks, method
        self.width = min(peaks.width, method.n_max_peaks or 8192, 8192)
        mz = np.ascontiguousarray(peaks.mz[:, : self.width], dtype=method.precision)
        intensities = np.ascontiguousarray(peaks.intensities[:, : self.width], dtype=method.precision)
        weights, norms = peak_weights(mz, intensities, peaks.lengths, method.mz_power, method.intensity_power)
        self.device_rows = tuple(
            cuda.to_device(a) for a in (mz, weights, norms, peaks.lengths, peaks.precursor_mz)
        )
        # Bound per-thread local memory even if the public candidate limit is large.
        self.limit = min(method.match_limit, 512, max(1, 3 * self.width**2))
        self.kernel = _alignment_kernel(
            _scratch_size(self.width), _scratch_size(self.limit), method.precision
        )
        self.set_maps(np.empty(0, dtype=np.int32))

    def set_maps(self, maps):
        self.maps = maps
        self.device_maps = cuda.to_device(maps)

    def batch(self, endpoints, starts, steps, *, return_pairs=True):
        n = len(endpoints)
        assignments = cuda.to_device(np.full((n, self.width), -1, dtype=np.int32))
        scores = cuda.device_array(n, dtype=self.method.precision)
        counts = cuda.device_array(n, dtype=np.int32)
        starts, steps = np.asarray(starts, dtype=np.int64), np.asarray(steps, dtype=np.int64)
        self.kernel[(n + 63) // 64, min(n, 64)](
            *self.device_rows,
            cuda.to_device(np.asarray(endpoints, dtype=np.intp)),
            self.method.tolerance,
            self.limit,
            cuda.to_device(starts),
            cuda.to_device(steps),
            self.device_maps,
            scores,
            counts,
            assignments,
        )
        host_maps = assignments.copy_to_host() if return_pairs else None
        for i, (score, count) in enumerate(zip(scores.copy_to_host(), counts.copy_to_host())):
            if count < 0:
                score, pairs = _recover(
                    self.peaks, self.method, *endpoints[i], steps[starts[i] : starts[i + 1]], self.maps
                )
                yield score, len(pairs), pairs if return_pairs else None
            else:
                pairs = None
                if return_pairs:
                    active = np.flatnonzero(host_maps[i] >= 0)
                    pairs = tuple(zip(active.tolist(), host_maps[i, active].tolist()))
                yield float(score), int(count), pairs
