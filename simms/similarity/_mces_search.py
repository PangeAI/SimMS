# SPDX-License-Identifier: MIT
"""Graph-local integer bounds. All weights and distances are in half-bond units."""
from collections import Counter, namedtuple
from threading import Lock

import numpy as np
from numba import cuda, njit, prange


# Numba's simulator installs one process-wide fake CUDA module during each
# launch. Serialize those launches only. Actual device workspaces are per call.
simulator_launch = Lock()

Graph = namedtuple("Graph", "atoms bonds adjacent signatures reverse weight step")
Library = namedtuple("Library", "meta atoms bonds adjacent signatures reverse table")


def pack(graphs):
    meta = np.zeros((len(graphs) + 1, 5), np.int64)
    registry, channels, masks = {}, {}, []
    signatures = []
    for i, g in enumerate(graphs):
        meta[i + 1, :3] = meta[i, :3] + (len(g.vertices), len(g.neighbors), g.adjacency.size)
        meta[i, 3:] = g.weight, g.weight_gcd
        for element, _, _, start, count in g.vertices:
            neighbors = g.neighbors[start:start + count, 1:]
            key = (element, neighbors.tobytes())
            if key not in registry:
                registry[key] = len(registry)
                counts = Counter((el, level) for el, weight in neighbors for level in range(1, weight + 1))
                masks.append([channels.setdefault((element, el, level, rank), len(channels))
                              for (el, level), degree in counts.items() for rank in range(degree)])
            signatures.append(registry[key])
    signatures = np.asarray(signatures, np.int32)
    features = np.zeros((len(masks), len(channels)), np.int32)
    for i, indices in enumerate(masks):
        features[i, indices] = 1
    # Very diverse libraries can use the direct incident merge in place of a quadratic table.
    table = features @ features.T if len(masks)**2 <= 4_000_000 else np.empty((0, 0), np.int32)
    hist = np.zeros((len(graphs), len(channels)), np.int32)
    for i in range(len(graphs)):
        hist[i] = features[signatures[meta[i, 0]:meta[i + 1, 0]]].sum(axis=0)
    # Common channels first lets the L1 screen reject most pairs using a prefix.
    order = np.argsort(hist.sum(axis=0))[::-1]
    count_type = np.min_scalar_type(int(hist.max(initial=0)))
    hist = np.ascontiguousarray(hist[:, order], dtype=count_type)
    hist = np.pad(hist, ((0, 0), (0, -hist.shape[1] % 4)))
    atoms = np.concatenate([g.vertices for g in graphs])
    bonds = np.concatenate([g.neighbors for g in graphs])
    reverse = np.empty(len(bonds), np.int32)
    for g, start in zip(graphs, meta[:, 1]):
        reverse[start:start + len(g.neighbors)] = reverse_edges(g.vertices, g.neighbors)
    return Library(meta, atoms, bonds, np.concatenate([g.adjacency.ravel() for g in graphs]),
                   signatures, reverse, table), hist


@njit(cache=True)
def reverse_edges(atoms, bonds):
    reverse = np.empty(len(bonds), np.int32)
    for i in range(len(atoms)):
        for e in range(atoms[i, 3], atoms[i, 3] + atoms[i, 4]):
            j = bonds[e, 0]
            for f in range(atoms[j, 3], atoms[j, 3] + atoms[j, 4]):
                if bonds[f, 0] == i:
                    reverse[e] = f
                    break
    return reverse


@njit(cache=True, inline="always")
def graph(lib, i):
    start, end = lib.meta[i], lib.meta[i + 1]
    return Graph(lib.atoms[start[0]:end[0]], lib.bonds[start[1]:end[1]],
                 lib.adjacent[start[2]:end[2]], lib.signatures[start[0]:end[0]],
                 lib.reverse[start[1]:end[1]], start[3], start[4])


def _passes(i, j, weights, hist, limit):
    if abs(weights[i] - weights[j]) > limit:
        return False
    # Each undirected edge contributes at both ends, so half the L1
    # difference is the doubled-weight histogram bound. Pad the final group.
    difference = 0
    for group in range(hist.shape[1] // 4):
        for offset in range(4):
            f = group * 4 + offset
            difference += abs(np.int64(hist[i, f]) - np.int64(hist[j, f]))
        if difference > 2 * limit:
            return False
    return True


_cpu_passes = njit(inline="always")(_passes)
_gpu_passes = cuda.jit(device=True, inline=True)(_passes)


@njit(parallel=True, nogil=True, cache=True)
def _unary_words(hist, offsets, words):
    result = np.zeros((len(hist), words), np.uint32)
    for i in prange(len(hist)):
        for f in range(hist.shape[1]):
            pos = offsets[f]
            stop = pos + np.int64(hist[i, f])
            while pos < stop:
                bit = pos % 32
                width = min(32 - bit, stop - pos)
                mask = ((np.uint64(1) << width) - np.uint64(1)) << bit
                result[i, pos // 32] |= np.uint32(mask)
                pos += width
    return result


def device_features(hist):
    """Unary counts turn histogram L1 distance into Hamming distance.

    Reserve one bit per rank up to each observed channel maximum. Keep wide
    counts in their original representation when the bitset would be larger.
    """
    offsets = np.zeros(hist.shape[1] + 1, np.int64)
    np.cumsum(hist.max(axis=0), dtype=np.int64, out=offsets[1:])
    words = (offsets[-1] + 31) // 32
    if 4 * words <= hist.strides[0]:
        return _unary_words(hist, offsets, words), True
    return hist, False


@cuda.jit
def screen_kernel(left, right, weights, features, packed, limit, keep):
    k = cuda.grid(1)
    if k < len(left):
        i, j = left[k], right[k]
        if not packed:
            keep[k] = _gpu_passes(i, j, weights, features, limit)
        elif abs(weights[i] - weights[j]) > limit:
            keep[k] = False
        else:
            difference = 0
            for word in range(features.shape[1]):
                difference += cuda.popc(np.uint32(features[i, word] ^ features[j, word]))
            keep[k] = difference <= 2 * limit


@njit(parallel=True, nogil=True, cache=True)
def cpu_screen(left, right, weights, hist, limit):
    keep = np.empty(len(left), np.bool_)
    for k in prange(len(left)):
        keep[k] = _cpu_passes(left[k], right[k], weights, hist, limit)
    return keep


@njit(cache=True, inline="always")
def _incident(a, b, na, nb, left_after, occupied):
    """Maximum incident overlap by neighbor element, optionally across a DFS cut."""
    p, q = a[3], b[3]
    end_p, end_q = p + a[4], q + b[4]
    value = 0
    while p < end_p and q < end_q:
        if left_after >= 0 and na[p, 0] <= left_after:
            p += 1
        elif left_after >= 0 and occupied[nb[q, 0]]:
            q += 1
        elif na[p, 1] < nb[q, 1]:
            p += 1
        elif na[p, 1] > nb[q, 1]:
            q += 1
        else:
            value += min(na[p, 2], nb[q, 2])
            p += 1
            q += 1
    return value


@njit(cache=True, inline="always")
def _move_gain(atom, neighbors, adjacency, size, mapping, old, new, exclude):
    """Change in conserved weight when moving one end of each incident edge."""
    gain = 0
    for k in range(atom[3], atom[3] + atom[4]):
        other = neighbors[k, 0]
        target = mapping[other]
        if other != exclude and target >= 0:
            weight = neighbors[k, 2]
            if new >= 0:
                gain += min(weight, int(adjacency[new * size + target]))
            if old >= 0:
                gain -= min(weight, int(adjacency[old * size + target]))
    return gain


@njit(cache=True)
def feasible(a, b, na, adj_b, total, lower, seed, inverse):
    size = len(b)
    best = 0
    for i in range(len(a)):
        j = seed[i]
        if j >= 0:
            for k in range(a[i, 3], a[i, 3] + a[i, 4]):
                src = na[k, 0]
                dst = seed[src]
                if src < i and dst >= 0:
                    best += min(na[k, 2], int(adj_b[j * size + dst]))
    if total - 2 * best == lower:
        return best
    # Improve the feasible LAP seed by element-preserving swaps, including
    # moving into a free target. Strict improvements guarantee termination.
    for j in range(size):
        inverse[j] = -1
    for i in range(len(a)):
        if seed[i] >= 0:
            inverse[seed[i]] = i
    while True:
        gain, src, dst = 0, 0, 0
        for i in range(len(a)):
            old = seed[i]
            for j in range(size):
                h = inverse[j]
                if a[i, 0] != b[j, 0] or (h >= 0 and h <= i and old >= 0):
                    continue
                delta = _move_gain(a[i], na, adj_b, size, seed, old, j, h)
                if h >= 0:
                    delta += _move_gain(a[h], na, adj_b, size, seed, j, old, i)
                if delta > gain:
                    gain, src, dst = delta, i, j
        if not gain:
            break
        old, h = seed[src], inverse[dst]
        if h >= 0:
            seed[h] = old
        if old >= 0:
            inverse[old] = h
        seed[src], inverse[dst] = dst, src
        best += gain
        if total - 2 * best == lower:
            return best

    return best


@njit(cache=True)
def lap(a, b, profits):
    """Rectangular Hungarian per element. Return a feasible seed and dual reduced costs."""
    n, m = len(a.atoms), len(b.atoms)
    mapping = np.full(n, -1, np.int32)
    reduced = np.zeros((n, m), np.int64)
    width = max(n, m)
    cost = np.empty((min(n, m), width), np.int64)
    u, v, slack = np.empty((3, width + 1), np.int64)
    owner, parent = np.empty((2, width + 1), np.int32)
    used = np.empty(width + 1, np.bool_)
    p = q = overlap = 0
    while p < n and q < m:
        element = a.atoms[a.atoms[p, 2], 0]
        other = b.atoms[b.atoms[q, 2], 0]
        if element < other:
            p += 1
            continue
        if other < element:
            q += 1
            continue
        end, stop = p + 1, q + 1
        while end < n and a.atoms[a.atoms[end, 2], 0] == element:
            end += 1
        while stop < m and b.atoms[b.atoms[stop, 2], 0] == element:
            stop += 1
        nr, nc = end - p, stop - q
        transpose = nr > nc
        if transpose:
            nr, nc = nc, nr
        for i in range(nr):
            for j in range(nc):
                x, y = (j, i) if transpose else (i, j)
                cost[i, j] = -profits[a.atoms[p + x, 2], b.atoms[q + y, 2]]
        owner[:nc + 1] = 0
        v[:nc + 1] = 0
        for i in range(1, nr + 1):
            u[i] = cost[i - 1, 0]
            for j in range(1, nc):
                u[i] = min(u[i], cost[i - 1, j])
            # Subtract existing column prices before choosing an augmenting path.
            owner[0] = i
            slack[:nc + 1] = 1 << 60
            used[:nc + 1] = False
            j = 0
            while True:
                used[j] = True
                row = owner[j]
                delta, next_j = 1 << 60, 0
                for k in range(1, nc + 1):
                    if not used[k]:
                        r = cost[row - 1, k - 1] - u[row] - v[k]
                        if r < slack[k]:
                            slack[k], parent[k] = r, j
                        if slack[k] < delta or (slack[k] == delta and owner[k] == 0):
                            delta, next_j = slack[k], k
                            if delta == 0 and owner[k] == 0:
                                break
                for k in range(nc + 1):
                    if used[k]:
                        u[owner[k]] += delta
                        v[k] -= delta
                    else:
                        slack[k] -= delta
                j = next_j
                if owner[j] == 0:
                    break
            while j:
                previous = parent[j]
                owner[j] = owner[previous]
                j = previous
        for j in range(nc):
            for i in range(nr):
                x, y = (j, i) if transpose else (i, j)
                src, dst = a.atoms[p + x, 2], b.atoms[q + y, 2]
                reduced[src, dst] = cost[i, j] - u[i + 1] - v[j + 1]
                if owner[j + 1] == i + 1:
                    mapping[src] = dst
                    overlap += profits[src, dst]
        p, q = end, stop
    return overlap, mapping, reduced


@njit(cache=True)
def improve(a, b, seed, lower):
    inverse = np.empty(len(b.atoms), np.int32)
    total = a.weight + b.weight
    overlap = feasible(a.atoms, b.atoms, a.bonds, b.adjacent, total, lower, seed, inverse)
    return total - 2 * overlap


@njit(cache=True)
def search(a, b, profits, relaxed, reduced, seed, best, lower, limit, cap):
    """Bounded DFS. Each edge is fixed, crosses the frontier, or is wholly unassigned."""
    n, m = len(a.atoms), len(b.atoms)
    total = a.weight + b.weight
    mapping = np.full(n, -1, np.int32)
    used = np.zeros(m, np.bool_)
    cursor, matched, free_a, free_b, penalties, charged = np.zeros((6, n), np.int64)
    free_a[0], free_b[0] = a.weight, b.weight
    depth = frames = 0
    while depth >= 0:
        col = cursor[depth]
        cursor[depth] += 1
        if col > m:
            depth -= 1
            if depth >= 0 and mapping[depth] >= 0:
                used[mapping[depth]] = False
            continue
        preferred = seed[depth]
        if preferred >= 0:
            if col == 0:
                col = preferred
            elif col <= preferred:
                col -= 1
        atom = a.atoms[depth]
        if col == m:
            surplus = 0
            for i in range(depth, n):
                surplus += a.atoms[i, 0] == atom[0]
            for j in range(m):
                surplus -= b.atoms[j, 0] == atom[0] and not used[j]
            if surplus <= 0:
                continue
            col = -1
        elif used[col] or atom[0] != b.atoms[col, 0]:
            continue
        frames += 1
        if frames > cap:
            return -1, best
        penalty, loss = penalties[depth], charged[depth]
        if col >= 0:
            penalty += reduced[depth, col]
            loss += profits[depth, col]
        if total - relaxed + penalty > min(limit, best - 1):
            continue
        mapping[depth] = col
        common, left, right = matched[depth], free_a[depth], free_b[depth]
        for e in range(atom[3], atom[3] + atom[4]):
            i, weight = a.bonds[e, 0], a.bonds[e, 2]
            if i > depth:
                left -= weight
            elif col >= 0 and mapping[i] >= 0:
                common += min(weight, b.adjacent[col * m + mapping[i]])
        if col >= 0:
            used[col] = True
            for f in range(b.atoms[col, 3], b.atoms[col, 3] + b.atoms[col, 4]):
                if not used[b.bonds[f, 0]]:
                    right -= b.bonds[f, 2]
        best = min(best, total - 2 * common)
        if best == lower:
            return best, best
        frontier = 0
        for h in range(depth + 1):
            if mapping[h] >= 0:
                frontier += _incident(a.atoms[h], b.atoms[mapping[h]], a.bonds, b.bonds, depth, used)
        upper = min(common + frontier + min(left, right),
                    (relaxed - penalty - loss + 2 * common + frontier) // 2)
        if depth + 1 < n and total - 2 * upper <= min(limit, best - 1):
            depth += 1
            cursor[depth] = 0
            matched[depth], free_a[depth], free_b[depth] = common, left, right
            penalties[depth], charged[depth] = penalty, loss
        elif col >= 0:
            used[col] = False
    return best, best


@njit(cache=True)
def front_one(lib, i, j, limit, frame_cap):
    a, b = graph(lib, i), graph(lib, j)
    n, m = len(a.atoms), len(b.atoms)
    total = a.weight + b.weight
    profits = np.empty((n, m), np.int32)
    for h in range(n):
        for k in range(m):
            if len(lib.table):
                profits[h, k] = lib.table[a.signatures[h], b.signatures[k]]
            else:
                profits[h, k] = _incident(a.atoms[h], b.atoms[k], a.bonds, b.bonds, -1, a.signatures)
    overlap, seed, reduced = lap(a, b, profits)
    bound = total - overlap
    if bound > limit:
        return bound, -2, total
    step = max(1, 2 * np.gcd(a.step, b.step))
    lower = total - (overlap // step) * step
    if lower > limit:
        return lower, -1, total
    best = improve(a, b, seed, lower)
    if best == lower:
        return lower, best, best
    distance, best = search(a, b, profits, overlap, reduced, seed, best, lower, limit, frame_cap)
    return lower, distance, best


@njit(parallel=True, nogil=True, cache=True)
def front(lib, left, right, limit, frame_cap):
    result = np.empty((len(left), 3), np.int64)
    for k in prange(len(left)):
        result[k, 0], result[k, 1], result[k, 2] = front_one(
            lib, left[k], right[k], limit, frame_cap)
    return result
