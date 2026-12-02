"""Bounded CUDA greedy assignment and exact matchms recovery for oversized pairs."""

from functools import lru_cache
from math import inf, isnan, log2, sqrt

import numpy as np
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from numba import cuda, float32, float64, int32, njit, uint8, uint32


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


def exact_score(left, right, shifts, tolerance, mz_power, intensity_power, *, raise_zero_division=False):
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
        if raise_zero_division:
            raise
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
# The Wave 1 launch ABI passes False for fixed shift and True for modified cosine.
NEUTRAL_LOSS_ONLY = 2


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
        # In neutral-loss-only mode let
        # matchms distinguish a zero norm with matches (undefined cosine) from
        # a zero norm without matches (score zero).
        neutral_only = modified == NEUTRAL_LOSS_ONLY
        if truncated or (neutral_only and nr and nq and (rn[i] == 0 or qn[j] == 0)):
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
            delta = rp[i] - qp[j]
            count = _collect(
                rmz[i],
                rw[i],
                nr,
                qmz[j],
                qw[j],
                nq,
                tolerance,
                delta if neutral_only else shift,
                0,
                limit,
                left,
                right,
                order,
                values,
                count_only,
            )
            if count >= 0 and modified and not neutral_only and abs(delta) > tolerance:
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


ENTROPY_HYBRID_CAP = 8192


@lru_cache(maxsize=64)
def entropy_kernel(mode, words):
    """Walk sorted fragment/loss masses; only hybrid needs per-pair peak bitsets."""
    fragments = mode != "neutral_loss"
    losses = mode != "fragment"
    hybrid = fragments and losses

    @cuda.jit
    def kernel(left, lo, lp, right, ro, rp, positions, tolerance, use_ppm, diagonal, out):
        k = cuda.grid(1)
        if k >= out.size:
            return
        width = rp.size
        pos = positions[k] if positions.size else k
        i, j = pos // width, pos % width
        if diagonal and i > j:
            return
        begin_l, begin_r = lo[i], ro[j]
        size_l, size_r = lo[i + 1] - begin_l, ro[j + 1] - begin_r
        use_losses = losses and not (isnan(lp[i]) or isnan(rp[j]))
        track = hybrid and use_losses
        used_l = cuda.local.array(words, uint32)
        used_r = cuda.local.array(words, uint32)

        total = 0.0
        if track and max(size_l, size_r) > ENTROPY_HYBRID_CAP:
            total = -inf  # Exact host walk before dense/sparse output.
        else:
            if track:
                for w in range((size_l + 31) // 32):
                    used_l[w] = 0
                for w in range((size_r + 31) // 32):
                    used_r[w] = 0
            for phase in range(2):
                reverse = phase == 1
                if (reverse and not use_losses) or (not reverse and not fragments):
                    continue
                a, b = (size_l - 1, size_r - 1) if reverse else (0, 0)
                step = -1 if reverse else 1
                score = 0.0
                while 0 <= a < size_l and 0 <= b < size_r:
                    if track and reverse:
                        if used_l[a // 32] & (uint32(1) << uint32(a % 32)):
                            a -= 1
                            continue
                        if used_r[b // 32] & (uint32(1) << uint32(b % 32)):
                            b -= 1
                            continue
                    x, y = begin_l + a, begin_r + b
                    p, q = left[x, 1], right[y, 1]
                    if p <= 0.0:
                        a += step
                        continue
                    if q <= 0.0:
                        b += step
                        continue
                    m, n = left[x, 0], right[y, 0]
                    if reverse:
                        m, n = lp[i] - m, rp[j] - n
                    limit = tolerance * 1e-6 * 0.5 * (m + n) if use_ppm else tolerance
                    if abs(m - n) <= limit:
                        combined = p + q
                        score += combined * log2(combined) - left[x, 2] - right[y, 2]
                        if track and not reverse:
                            used_l[a // 32] |= uint32(1) << uint32(a % 32)
                            used_r[b // 32] |= uint32(1) << uint32(b % 32)
                        a += step
                        b += step
                    elif m < n:
                        a += step
                    else:
                        b += step
                total += score
        out[k] = total
        if diagonal and i != j:
            out[j * width + i] = total

    return kernel
