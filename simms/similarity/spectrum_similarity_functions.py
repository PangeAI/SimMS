"""Bounded CUDA greedy assignment and exact matchms recovery for oversized pairs."""

from functools import lru_cache
from math import sqrt

import numpy as np
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from numba import cuda, float32, float64, int32, njit, uint8


@njit(fastmath=True)
def _squared_norm(weighted):
    # Use the same reduction and math flags as matchms.score_best_matches.
    return np.sum(weighted**2)


@njit
def peak_weights(mz, intensity, lengths, mz_power, intensity_power):
    """Compute each weight once. Padding must never be raised to a power."""
    weights = np.zeros_like(mz)
    norms = np.zeros(len(lengths), dtype=mz.dtype)
    for i in range(len(lengths)):
        n = min(lengths[i], mz.shape[1])
        for j in range(n):
            weights[i, j] = mz[i, j] ** mz_power * intensity[i, j] ** intensity_power
        norms[i] = _squared_norm(weights[i, :n])
    return weights, norms


def exact_score(left, right, shifts, tolerance, mz_power, intensity_power):
    """Use matchms's candidate generation, reversed stable sort, assignment and normalization."""
    pairs = []
    for shift in shifts:
        candidates = collect_peak_pairs(left, right, tolerance, shift, mz_power, intensity_power)
        if candidates is not None:
            pairs.append(candidates)
    if not pairs:
        return 0.0, 0
    candidates = np.concatenate(pairs)
    order = np.argsort(candidates[:, 2], kind="stable")[::-1]
    try:
        return score_best_matches(candidates[order], left, right, mz_power, intensity_power)
    except ZeroDivisionError:
        # matchms divides by zero when all valid weights on one side are zero.
        return 0.0, 0


@cuda.jit(device=True)
def _higher_priority(values, a, b):
    # Reversing a stable ascending sort puts the later candidate first on ties.
    return values[a] > values[b] or (values[a] == values[b] and a > b)


@cuda.jit(device=True)
def _sift_down(order, values, root, size):
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and _higher_priority(values, order[child + 1], order[child]):
            child += 1
        if not _higher_priority(values, order[child], order[root]):
            break
        order[root], order[child] = order[child], order[root]
        root = child


@cuda.jit(device=True)
def _collect(
    rmz, rw, nr, qmz, qw, nq, tolerance, shift, count, limit, left, right, order, values, count_only
):
    start = 0
    for a in range(nr):
        # Keep inclusive bounds in double precision even for rounded FP32 input.
        mass = float64(rmz[a])
        low, high = mass - tolerance, mass + tolerance
        for b in range(start, nq):
            shifted = float64(qmz[b]) + shift
            if shifted > high:
                break
            if shifted < low:
                start = b + 1
                continue
            if count == limit:
                return -1
            if not count_only:
                left[count], right[count] = a, b
                values[count] = rw[a] * qw[b]
                order[count] = count
            count += 1
    return count


# Above this size local arrays can exhaust device memory at launch. Count
# candidates first, then use bounded batches of global scratch for large heaps.
LOCAL_CANDIDATES = 2048


@lru_cache(maxsize=64)
def cosine_kernel(width, capacity, precision, count_only=False):
    """One thread per requested pair. Local scratch sizes are compile-time constants."""
    real = float64 if precision == "float64" else float32

    global_heap = capacity > LOCAL_CANDIDATES
    local_capacity = 1 if global_heap else capacity

    @cuda.jit
    def kernel(
        rmz,
        rw,
        rn,
        rlen,
        rp,
        qmz,
        qw,
        qn,
        qlen,
        qp,
        positions,
        tolerance,
        shift,
        modified,
        limit,
        diagonal,
        out,
        retry,
        heap_indices,
        heap_values,
        offset_k,
        num_pairs,
    ):
        lane = cuda.grid(1)
        k = offset_k + lane
        if lane >= num_pairs:
            return
        position = positions[k] if positions.size else k
        i, j = position // qmz.shape[0], position % qmz.shape[0]
        if diagonal and i > j:
            return  # The upper-triangle thread writes both entries.
        # A counting pass can already have identified a true overflow.
        if retry[k] < 0:
            return
        out[0, k], out[1, k], retry[k] = 0, 0, 0
        nr, nq = rlen[i], qlen[j]
        truncated = nr > rmz.shape[1] or nq > qmz.shape[1]
        if truncated:
            retry[k] = -1
        elif rn[i] != 0 and qn[j] != 0:
            if global_heap:
                left, right, order = heap_indices[lane, 0], heap_indices[lane, 1], heap_indices[lane, 2]
                values = heap_values[lane]
            else:
                left = cuda.local.array(local_capacity, int32)
                right = cuda.local.array(local_capacity, int32)
                order = cuda.local.array(local_capacity, int32)
                values = cuda.local.array(local_capacity, real)
            count = _collect(
                rmz[i],
                rw[i],
                nr,
                qmz[j],
                qw[j],
                nq,
                tolerance,
                shift,
                0,
                limit,
                left,
                right,
                order,
                values,
                count_only,
            )
            delta = rp[i] - qp[j]
            if count >= 0 and modified and abs(delta) > tolerance:
                count = _collect(
                    rmz[i],
                    rw[i],
                    nr,
                    qmz[j],
                    qw[j],
                    nq,
                    tolerance,
                    delta,
                    count,
                    limit,
                    left,
                    right,
                    order,
                    values,
                    count_only,
                )

            if count_only or count < 0:
                retry[k] = count
            elif count:
                used_r = cuda.local.array(width, uint8)
                used_q = cuda.local.array(width, uint8)
                for a in range(nr):
                    used_r[a] = 0
                for b in range(nq):
                    used_q[b] = 0
                for root in range(count // 2 - 1, -1, -1):
                    _sift_down(order, values, root, count)
                total, matches = real(0), 0
                while count:
                    edge = order[0]
                    a, b = left[edge], right[edge]
                    if not used_r[a] and not used_q[b]:
                        total += values[edge]
                        matches += 1
                        used_r[a], used_q[b] = 1, 1
                    count -= 1
                    order[0] = order[count]
                    _sift_down(order, values, 0, count)
                # matchms fastmath takes one sqrt of the product of squared norms.
                out[0, k], out[1, k] = total / sqrt(rn[i] * qn[j]), matches
        if diagonal and i != j:
            other = j * qmz.shape[0] + i
            out[0, other], out[1, other] = out[0, k], out[1, k]
            retry[other] = 0

    return kernel
