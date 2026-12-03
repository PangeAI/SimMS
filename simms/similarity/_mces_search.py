# SPDX-License-Identifier: MIT
"""Integer MCES bounds and depth-first search, specialized for CUDA or CPU JIT.

Weights, lower bounds and distances inside the search use doubled bond order.
An overlapping edge saves its weight in *both* graphs. No connectivity
constraint is imposed on the matched edges.
"""
import numpy as np
from numba import cuda


def _objective_bound(total, lower, divisor_a, divisor_b):
    """Round the search target to an attainable distance, preserving the public LAP bound."""
    while divisor_b:
        divisor_a, divisor_b = divisor_b, divisor_a % divisor_b
    step = max(1, 2 * divisor_a)
    return lower + (total - lower) % step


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


def _assignment(cost, size, w):
    """Shortest augmenting path Hungarian LAP. w[2, j] gives row for column j."""
    u, v, owner, parent, slack, used = w[0], w[1], w[2], w[3], w[4], w[5]
    for j in range(size + 1):
        u[j] = v[j] = owner[j] = 0
    for i in range(1, size + 1):
        owner[0] = i
        for j in range(size + 1):
            slack[j] = 2147483647
            used[j] = 0
        j = 0
        while True:
            used[j] = 1
            row = owner[j]
            delta, next_j = 2147483647, 0
            for k in range(1, size + 1):
                if not used[k]:
                    reduced = cost[row - 1, k - 1] - u[row] - v[k]
                    if reduced < slack[k]:
                        slack[k], parent[k] = reduced, j
                    if slack[k] < delta:
                        delta, next_j = slack[k], k
            for k in range(size + 1):
                if used[k]:
                    u[owner[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = next_j
            if owner[j] == 0:
                break
        while j:
            k = parent[j]
            owner[j] = owner[k]
            j = k


def _specialize(compile_fn, gpu=False):
    incident = compile_fn(_incident)
    assignment = compile_fn(_assignment)
    move_gain = compile_fn(_move_gain)

    @compile_fn
    def bounds(a, b, na, nb, total, limit, stronger, cost, w, seed, dual_a, dual_b):
        # Zipped, degree-descending lists within equal-element groups.
        p = q = overlap = 0
        while p < len(a) and q < len(b):
            x, y = a[a[p, 2]], b[b[q, 2]]
            if x[0] < y[0]:
                p += 1
            elif x[0] > y[0]:
                q += 1
            else:
                overlap += min(x[1], y[1])
                p += 1
                q += 1
        weak = total - overlap
        if weak > limit and not stronger:
            return weak
        for i in range(len(a)):
            seed[i] = -1
            dual_a[i] = 0
        for j in range(len(b)):
            dual_b[j] = 0
        p = q = overlap = 0
        while p < len(a) and q < len(b):
            el, er = a[a[p, 2], 0], b[b[q, 2], 0]
            if el < er:
                p += 1
                continue
            if er < el:
                q += 1
                continue
            end_p, end_q = p + 1, q + 1
            while end_p < len(a) and a[a[end_p, 2], 0] == el:
                end_p += 1
            while end_q < len(b) and b[b[end_q, 2], 0] == el:
                end_q += 1
            rows, cols = end_p - p, end_q - q
            size = max(rows, cols)
            for i in range(size):
                for j in range(size):
                    value = 0
                    if i < rows and j < cols:
                        value = incident(a[a[p + i, 2]], b[b[q + j, 2]], na, nb, -1, w[0])
                    cost[i, j] = -value
            assignment(cost, size, w)
            for i in range(rows):
                dual_a[a[p + i, 2]] = -w[0, i + 1]
            for j in range(cols):
                dual_b[b[q + j, 2]] = -w[1, j + 1]
                i = w[2, j + 1] - 1
                if i < rows:
                    seed[a[p + i, 2]] = b[q + j, 2]
                    overlap -= cost[i, j]
            p, q = end_p, end_q
        return total - overlap

    @compile_fn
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
                    delta = move_gain(a[i], na, adj_b, size, seed, old, j, h)
                    if h >= 0:
                        delta += move_gain(a[h], na, adj_b, size, seed, j, old, i)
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

    @compile_fn
    def explore(a, b, na, nb, adj_b, wa, wb, lower, limit, cap, seed, dual_a, dual_b,
                w, best, first, stride, shared):
        size = len(b)
        total = wa + wb
        mapping, used, cursor = w[0], w[1], w[2]
        matched, free_a, free_b = w[3], w[4], w[5]
        for j in range(size):
            used[j] = 0
        dual = w[6]
        dual[0] = 0
        for i in range(len(a)):
            dual[0] += dual_a[i]
        for j in range(size):
            dual[0] += dual_b[j]
        depth = frames = 0
        cursor[0], matched[0] = first, 0
        free_a[0], free_b[0] = wa, wb
        while depth >= 0:
            candidate = cursor[depth]
            if candidate > size:
                depth -= 1
                if depth >= 0 and mapping[depth] >= 0:
                    used[mapping[depth]] = 0
                continue
            cursor[depth] += stride if depth == 0 else 1
            # Visit the assignment seed first, followed by all other targets and deletion.
            preferred = seed[depth]
            if preferred >= 0:
                if candidate == 0:
                    candidate = preferred
                elif candidate <= preferred:
                    candidate -= 1
            atom = a[depth]
            if candidate == size:
                # With nonnegative edge rewards a maximal same-element injection
                # always attains the optimum. Only a surplus source may be deleted.
                remaining = 0
                for i in range(depth, len(a)):
                    if a[i, 0] == atom[0]:
                        remaining += 1
                for j in range(size):
                    if b[j, 0] == atom[0] and not used[j]:
                        remaining -= 1
                if remaining <= 0:
                    continue
                candidate = -1
            elif used[candidate] or atom[0] != b[candidate, 0]:
                continue
            frames += 1
            if gpu and stride > 1:
                used_frames = cuda.atomic.add(shared, 0, 1) + 1
                best = cuda.atomic.max(shared, 1, best)
                if total - 2 * best == lower:
                    return lower, frames
            else:
                used_frames = frames
            if used_frames >= cap:
                return -1, frames
            mapping[depth] = candidate
            common = matched[depth]
            left_weight, right_weight = free_a[depth], free_b[depth]
            for k in range(atom[3], atom[3] + atom[4]):
                other, weight = na[k, 0], na[k, 2]
                if other > depth:
                    left_weight -= weight
                elif mapping[other] >= 0 and candidate >= 0:
                    common += min(weight, int(adj_b[candidate * size + mapping[other]]))
            if candidate >= 0:
                used[candidate] = 1
                for k in range(b[candidate, 3], b[candidate, 3] + b[candidate, 4]):
                    if not used[nb[k, 0]]:
                        right_weight -= nb[k, 2]
            # Any completion has three disjoint edge sets: fixed prefix edges,
            # edges crossing the cut, and edges wholly in the two unused suffixes.
            # Relax each frontier vertex to an independent neighbor assignment.
            remaining_dual = dual[depth] - dual_a[depth]
            if candidate >= 0:
                remaining_dual -= dual_b[candidate]
            frontier = 0
            for i in range(depth + 1):
                j = mapping[i]
                if j >= 0:
                    frontier += incident(a[i], b[j], na, nb, depth, used)
            # The LAP dual prices bound incident overlap for every unassigned
            # vertex pair. Each preserved edge is counted at both endpoints.
            upper = common + min(frontier + min(left_weight, right_weight),
                                 (frontier + remaining_dual) // 2)
            if common > best:
                best = common
                if gpu and stride > 1:
                    cuda.atomic.max(shared, 1, best)
                if total - 2 * best == lower:
                    return lower, frames
            if upper > best and total - 2 * upper <= limit and depth + 1 < len(a):
                depth += 1
                matched[depth], free_a[depth], free_b[depth] = common, left_weight, right_weight
                dual[depth] = remaining_dual
                cursor[depth] = 0
            elif candidate >= 0:
                used[candidate] = 0
        return total - 2 * best, frames

    @compile_fn
    def search(a, b, na, nb, adj_b, wa, wb, lower, limit, cap, seed, dual_a, dual_b, w):
        best = feasible(a, b, na, adj_b, wa + wb, lower, seed, w[0])
        if wa + wb - 2 * best == lower:
            return lower, 0
        return explore(a, b, na, nb, adj_b, wa, wb, lower, limit, cap, seed, dual_a, dual_b,
                       w, best, 0, 1, w[0])

    return bounds, search, feasible, explore


gpu_objective_bound = cuda.jit(device=True)(_objective_bound)
gpu_bounds, gpu_search, gpu_feasible, gpu_explore = _specialize(cuda.jit(device=True), gpu=True)


def pack(graphs):
    """One ragged, contiguous library. Adjacency and neighbor indices are graph-local."""
    offsets = np.zeros((len(graphs) + 1, 5), np.int64)
    for i, g in enumerate(graphs):
        offsets[i + 1, :3] = offsets[i, :3] + (len(g.elements), g.adjacency.size, len(g.neighbors))
        offsets[i, 3:] = g.weight, g.weight_gcd
    return (offsets, np.concatenate([g.vertices for g in graphs]),
            np.concatenate([g.adjacency.ravel() for g in graphs]),
            np.concatenate([g.neighbors for g in graphs]))


@cuda.jit
def filter_kernel(meta, vertices, neighbors, pairs, limit, stronger, costs, work, seeds, lower):
    k = cuda.grid(1)
    if k < len(pairs):
        i, j = pairs[k, 0], pairs[k, 1]
        if i < 0 or j < 0 or i == j:
            lower[k] = 0
            return
        a = vertices[meta[i, 0]:meta[i + 1, 0]]
        b = vertices[meta[j, 0]:meta[j + 1, 0]]
        na = neighbors[meta[i, 2]:meta[i + 1, 2]]
        nb = neighbors[meta[j, 2]:meta[j + 1, 2]]
        lower[k] = gpu_bounds(a, b, na, nb, meta[i, 3] + meta[j, 3], limit,
                              stronger, costs[k], work[k], seeds[k, 0], seeds[k, 1], seeds[k, 2])


@cuda.jit
def solve_kernel(meta, vertices, adjacency, neighbors, pairs, threshold, stronger, atom_cap,
                 frame_cap, lower, seeds, work, scores, exact, pending, count):
    k = cuda.blockIdx.x
    lane = cuda.threadIdx.x
    stride = cuda.blockDim.x
    i, j = pairs[k, 0], pairs[k, 1]
    if i < 0 or j < 0 or i == j:
        if lane == 0:
            valid = i >= 0 and j >= 0
            scores[k] = 0.0 if valid else np.nan
            exact[k] = valid
        return
    limit = threshold * 2
    lb = lower[k]
    if lb > limit:
        if lane == 0:
            scores[k] = lb / 2 if stronger else threshold
            exact[k] = False
        return
    a = vertices[meta[i, 0]:meta[i + 1, 0]]
    b = vertices[meta[j, 0]:meta[j + 1, 0]]
    distance = -1
    if max(len(a), len(b)) <= atom_cap:
        lb = gpu_objective_bound(meta[i, 3] + meta[j, 3], lb, meta[i, 4], meta[j, 4])
        if lb > limit:
            if lane == 0:
                scores[k], exact[k] = threshold, False
            return
        na = neighbors[meta[i, 2]:meta[i + 1, 2]]
        nb = neighbors[meta[j, 2]:meta[j + 1, 2]]
        adj = adjacency[meta[j, 1]:meta[j + 1, 1]]
        if max(len(a), len(b)) <= 64 and max(len(na), len(nb)) <= 256:
            # Cache graph data once per pair for the cooperating search lanes.
            vertex_cache = cuda.shared.array((2, 64, 5), np.int32)
            neighbor_cache = cuda.shared.array((2, 256, 3), np.int32)
            bond_cache = cuda.shared.array(4096, np.uint8)
            prices = cuda.shared.array((3, 64), np.int32)
            stack = cuda.shared.array((8, 7, 65), np.int32)
            shared = cuda.shared.array(3, np.int32)
            for v in range(lane, max(len(a), len(b)), stride):
                for col in range(5):
                    if v < len(a):
                        vertex_cache[0, v, col] = a[v, col]
                    if v < len(b):
                        vertex_cache[1, v, col] = b[v, col]
                if v < len(a):
                    prices[0, v] = seeds[k, 0, v]
                    prices[1, v] = seeds[k, 1, v]
                if v < len(b):
                    prices[2, v] = seeds[k, 2, v]
            for e in range(lane, max(len(na), len(nb)), stride):
                for col in range(3):
                    if e < len(na):
                        neighbor_cache[0, e, col] = na[e, col]
                    if e < len(nb):
                        neighbor_cache[1, e, col] = nb[e, col]
            for e in range(lane, len(adj), stride):
                bond_cache[e] = adj[e]
            cuda.syncthreads()
            local_a, local_b = vertex_cache[0, :len(a)], vertex_cache[1, :len(b)]
            wa, wb = meta[i, 3], meta[j, 3]
            if lane == 0:
                shared[0] = shared[2] = 0
                shared[1] = gpu_feasible(local_a, local_b, neighbor_cache[0], bond_cache,
                                         wa + wb, lb, prices[0], stack[0, 0])
            cuda.syncthreads()
            # Independent lanes enumerate disjoint root choices. All lanes
            # share the incumbent and one frame budget for the entire pair.
            lanes = min(stride, 8)
            initial = cuda.atomic.add(shared, 1, 0)
            if lane < lanes and wa + wb - 2 * initial > lb:
                distance, _ = gpu_explore(local_a, local_b, neighbor_cache[0], neighbor_cache[1],
                                          bond_cache, wa, wb, lb, limit, frame_cap, prices[0],
                                          prices[1], prices[2], stack[lane], initial, lane, lanes, shared)
                if distance < 0:
                    cuda.atomic.max(shared, 2, 1)
                else:
                    cuda.atomic.max(shared, 1, (wa + wb - distance) // 2)
            cuda.syncthreads()
            distance = wa + wb - 2 * shared[1]
            if shared[2] and distance > lb:
                distance = -1
        elif lane == 0:
            distance, _ = gpu_search(a, b, na, nb, adj, meta[i, 3], meta[j, 3], lb,
                                     limit, frame_cap, seeds[k, 0], seeds[k, 1], seeds[k, 2], work[k])
    if lane == 0:
        if distance < 0:
            slot = cuda.atomic.add(count, 0, 1)
            pending[slot] = k
        else:
            exact[k] = distance <= limit
            scores[k] = distance / 2 if distance <= limit else threshold
