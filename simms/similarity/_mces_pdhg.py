# SPDX-License-Identifier: MIT
"""PDHG iterates propose primal assignments and dual prices; integer checks certify them."""
from contextlib import nullcontext

import numpy as np
from numba import cuda, njit, prange

from ._mces_search import graph, improve, lap, simulator_launch


def _x_step(k, cp, ci, objective, tau, x, extra, y):
    start = cp[k]
    if objective[k] != 0:
        value = y[ci[start]] + y[ci[start + 1]] + y[ci[start + 2]] + y[ci[start + 3]]
    else:
        value = y[ci[start]] + y[ci[start + 1]]
        for t in range(start + 2, cp[k + 1]):
            value -= y[ci[t]]
    new = min(np.float32(1), max(np.float32(0), x[k] + tau[k] * (objective[k] - value)))
    extra[k] = np.float32(2) * new - x[k]
    x[k] = new


def _y_step(k, rp, ri, rhs, sigma, extra, y):
    start = rp[k]
    value = np.float32(0)
    if rhs[k] == 0:
        value = -extra[ri[start]]
        start += 1
    for t in range(start, rp[k + 1]):
        value += extra[ri[t]]
    y[k] = max(np.float32(0), y[k] + sigma[k] * (value - rhs[k]))


_x_cpu = njit(inline="always")(_x_step)
_y_cpu = njit(inline="always")(_y_step)
_x_gpu = cuda.jit(device=True, inline=True)(_x_step)
_y_gpu = cuda.jit(device=True, inline=True)(_y_step)


@cuda.jit
def px(cp, ci, objective, tau, x, extra, y):
    for k in range(cuda.grid(1), len(x), cuda.gridsize(1)):
        _x_gpu(k, cp, ci, objective, tau, x, extra, y)


@cuda.jit
def py(rp, ri, rhs, sigma, extra, y):
    for k in range(cuda.grid(1), len(y), cuda.gridsize(1)):
        _y_gpu(k, rp, ri, rhs, sigma, extra, y)


@njit(parallel=True, nogil=True, cache=True)
def cpu_iterations(offsets, iterations, cp, ci, rp, ri, objective, rhs, tau, sigma, x, extra, y):
    for k in prange(len(offsets) - 1):
        for _ in range(iterations):
            for c in range(offsets[k, 0], offsets[k + 1, 0]):
                _x_cpu(c, cp, ci, objective, tau, x, extra, y)
            for r in range(offsets[k, 1], offsets[k + 1, 1]):
                _y_cpu(r, rp, ri, rhs, sigma, extra, y)


def iterate(model, offsets, iterations, gpu):
    cp, ci, rp, ri, obj, rhs, initial = model[:7]
    tau = (0.95 / np.maximum(1, np.diff(cp))).astype(np.float32)
    sigma = (0.95 / np.maximum(1, np.diff(rp))).astype(np.float32)
    x = np.zeros(len(obj), np.float32)
    if not gpu:
        y = initial.copy()
        cpu_iterations(offsets, iterations, cp, ci, rp, ri, obj, rhs, tau, sigma, x, np.empty_like(x), y)
        return x, y
    cp, ci, rp, ri, obj, rhs, tau, sigma, x, y = map(
        cuda.to_device, (cp, ci, rp, ri, obj, rhs, tau, sigma, x, initial))
    extra = cuda.device_array_like(x)
    block = 128
    nx, ny = (len(x) + block - 1) // block, (len(y) + block - 1) // block
    # Grid-stride loops let the simulator run the same kernels and iteration
    # counts without creating an OS thread for every row and column.
    simulated = cuda.config.ENABLE_CUDASIM
    if simulated:
        nx = ny = block = 1
    x_launch, y_launch = px[nx, block], py[ny, block]
    with simulator_launch if simulated else nullcontext():
        for _ in range(iterations):
            x_launch(cp, ci, obj, tau, x, extra, y)
            y_launch(rp, ri, rhs, sigma, extra, y)
    return x.copy_to_host(), y.copy_to_host()


@njit(cache=True)
def star_profits(a, b, prices, domain):
    """Assign each pair of incident stars independently under antisymmetric edge prices."""
    profits = np.zeros(domain.shape, np.int64)
    weights = np.zeros((4, 4), np.int64)
    # A four-neighbor star needs at most 16 subsets for its local matching.
    dp = np.empty(16, np.int64)
    for i in range(len(a.atoms)):
        for j in range(len(b.atoms)):
            if not domain[i, j]:
                continue
            e, f = a.atoms[i, 3], b.atoms[j, 3]
            end_e, end_f = e + a.atoms[i, 4], f + b.atoms[j, 4]
            while e < end_e and f < end_f:
                el, other = a.bonds[e, 1], b.bonds[f, 1]
                if el < other:
                    e += 1
                    continue
                if other < el:
                    f += 1
                    continue
                h, k = e + 1, f + 1
                while h < end_e and a.bonds[h, 1] == el:
                    h += 1
                while k < end_f and b.bonds[k, 1] == el:
                    k += 1
                nr, nc = h - e, k - f
                value = 0
                for p in range(nr):
                    best = 0
                    for q in range(nc):
                        x, y = e + p, f + q
                        w = max(0, 256 * min(a.bonds[x, 2], b.bonds[y, 2]) + prices[x, y])
                        if not domain[a.bonds[x, 0], b.bonds[y, 0]]:
                            w = 0
                        if nr <= 4 and nc <= 4:
                            weights[p, q] = w
                        best = max(best, w)
                    value += best
                if nr <= 4 and nc <= 4 and nr > 1:
                    if nc == 1:
                        value = weights[0, 0]
                        for p in range(1, nr):
                            value = max(value, weights[p, 0])
                    elif nr == 2 and nc == 2:
                        value = max(weights[0, 0] + weights[1, 1], weights[0, 1] + weights[1, 0])
                    else:
                        states = 1 << nc
                        dp[:states] = 0
                        for p in range(nr):
                            for mask in range(states - 1, 0, -1):
                                for q in range(nc):
                                    if mask & (1 << q):
                                        dp[mask] = max(dp[mask], dp[mask ^ (1 << q)] + weights[p, q])
                        value = dp[states - 1]
                profits[i, j] += value
                e, f = h, k
    return profits


@njit(cache=True)
def core_search(a, b, prices, domain, primal, lower, best, limit, step, budget):
    """Branch on a competing atom assignment using projected LAP reduced costs."""
    stack = [domain]
    total = a.weight + b.weight
    for node in range(budget):
        if len(stack) == 0 or best == lower:
            return best, True
        active = stack.pop()
        overlap, seed, reduced = lap(a, b, star_profits(a, b, prices, active))
        bound = max(lower, total - (overlap // (256 * step)) * step)
        cutoff = min(limit, best - step)
        if bound > cutoff:
            continue
        best = min(best, improve(a, b, seed, bound))
        cutoff = min(limit, best - step)
        if bound > cutoff:
            continue
        slack = overlap - (total - cutoff) * 256
        rows = np.zeros(len(a.atoms), np.int32)
        cols = np.zeros(len(b.atoms), np.int32)
        for i in range(len(rows)):
            for j in range(len(cols)):
                if reduced[i, j] > slack:
                    active[i, j] = False
                if active[i, j]:
                    rows[i] += 1
                    cols[j] += 1
        priority = -np.inf
        src = dst = -1
        for i in range(len(rows)):
            for j in range(len(cols)):
                if active[i, j] and (rows[i] > 1 or cols[j] > 1):
                    rank = (4 * (a.atoms[i, 4] + b.atoms[j, 4]) - 24 * abs(0.5 - primal[i, j])
                            - 0.2 * (rows[i] + cols[j]) + 2 * (seed[i] == j))
                    if rank > priority:
                        src, dst, priority = i, j, rank
        if src < 0:
            seed[:] = -1
            for i in range(len(rows)):
                for j in range(len(cols)):
                    if active[i, j]:
                        seed[i] = j
            best = min(best, improve(a, b, seed, lower))
            continue
        include = active.copy()
        include[src, :] = False
        include[:, dst] = False
        include[src, dst] = True
        active[src, dst] = False
        stack.append(active)
        stack.append(include)
    return best, len(stack) == 0


@njit(cache=True)
def certify(a, b, model, offsets, end, atoms, x, y, lower, best, limit, final, fix):
    total = a.weight + b.weight
    step = max(1, 2 * np.gcd(a.step, b.step))
    first, row = offsets[:2]
    n, m = len(a.atoms), len(b.atoms)
    domain = np.empty((n, m), np.bool_)
    primal = np.zeros((n, m), np.int32)
    c = first
    for i in range(n):
        for j in range(m):
            domain[i, j] = a.atoms[i, 0] == b.atoms[j, 0]
            if domain[i, j]:
                primal[i, j] = round(65536 * x[c])
                c += 1
    prices = np.zeros((len(a.bonds), len(b.bonds)), np.int64)
    for c in range(first + atoms, end[0]):
        e, f = model.edge_a[c], model.edge_b[c]
        t = model.cp[c]
        price = round(128 * (y[model.ci[t]] + y[model.ci[t + 1]] - y[model.ci[t + 2]] - y[model.ci[t + 3]]))
        prices[e, f] = price
        prices[a.reverse[e], b.reverse[f]] = -price
    overlap, dual_seed, _ = lap(a, b, star_profits(a, b, prices, domain))
    lower = max(lower, total - (overlap // (step * 256)) * step)
    if lower > limit:
        return lower, -2, best
    _, seed, _ = lap(a, b, primal)
    best = min(best, improve(a, b, seed, lower))
    if best != lower:
        best = min(best, improve(a, b, dual_seed, lower))
    if best == lower:
        return lower, best, best

    # For Ax <= b and 0 <= x <= 1, b'y + sum(max(c - A'y, 0))
    # bounds the maximum for ANY nonnegative y. Do all certificate arithmetic
    # in integers, including the final rounding onto the attainable lattice.
    scale = 1 << 20
    q = np.empty(end[1] - row, np.int64)
    bound = np.int64(0)
    for r in range(len(q)):
        q[r] = max(0, round(np.float64(y[row + r]) * scale))
        if model.rhs[row + r]:
            bound += q[r]
    reduced = np.empty(end[0] - first, np.int64)
    for c in range(first, end[0]):
        value = int(model.objective[c]) * scale
        for t in range(model.cp[c], model.cp[c + 1]):
            price = q[model.ci[t] - row]
            value += price if c < first + atoms and t >= model.cp[c] + 2 else -price
        reduced[c - first] = value
        bound += max(0, value)
    lower = max(lower, total - (bound // (scale * step)) * step)
    if lower > limit or lower == best or not final:
        return lower, (-2 if lower > limit else best if lower == best else -1), best

    # Deterministic perturbed 2-opt provides feasible incumbents only.
    state = np.uint32(274939)
    current = seed.copy()
    for attempt in range(96):
        if attempt % 8 == 0:
            current[:] = seed
        for h in range(2 + attempt % 5):
            state = np.uint32(1664525 * np.int64(state) + 1013904223)
            i = (state >> 8) % n
            state = np.uint32(1664525 * np.int64(state) + 1013904223)
            j = (state >> 8) % n
            if a.atoms[i, 0] == a.atoms[j, 0]:
                current[i], current[j] = current[j], current[i]
        score = improve(a, b, current, lower)
        if score < best:
            seed[:] = current
            best = score
            if lower == best:
                return lower, best, best
    cutoff = min(int(min(limit, total)), best - step)
    slack = bound - (total - cutoff) * scale
    for k in range(len(reduced)):
        fix[first + k] = 1 if reduced[k] > slack else -1 if reduced[k] < -slack else 0
    c = first
    for i in range(n):
        for j in range(m):
            if a.atoms[i, 0] == b.atoms[j, 0]:
                if fix[c] < 0:
                    domain[i, j] = False
                elif fix[c] > 0:
                    domain[i, :] = False
                    domain[:, j] = False
                    domain[i, j] = True
                c += 1
    for c in range(first + atoms, end[0]):
        if fix[c] < 0:
            e, f = model.edge_a[c], model.edge_b[c]
            # Deleting a column allows both local copies of that edge match to be omitted.
            prices[e, f] = prices[a.reverse[e], b.reverse[f]] = -256 * 255
    best, done = core_search(a, b, prices, domain, primal / 65536., lower, best, limit, step, 256)
    return lower, best if done else -1, best


@njit(parallel=True, nogil=True, cache=True)
def verify(lib, left, right, model, offsets, atoms, x, y, state, limit, final):
    fix = np.zeros(len(x), np.int8)
    for k in prange(len(left)):
        state[k, 0], state[k, 1], state[k, 2] = certify(
            graph(lib, left[k]), graph(lib, right[k]), model, offsets[k], offsets[k + 1],
            atoms[k], x, y, state[k, 0], state[k, 2], limit, final, fix)
    return fix
