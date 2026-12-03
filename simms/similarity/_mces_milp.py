# SPDX-License-Identifier: MIT
"""Exact oriented-edge HiGHS tail for capped searches and cyclic integrality gaps."""
from warnings import filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, vstack

from ._mces_model import allocate_model, dimensions, fill_model
from ._mces_search import Graph, reverse_edges


filterwarnings("ignore", message=r"Unrecognized options detected: .*'threads'.*",
               module=r"^simms\.similarity\._mces_milp$")


def _cycle(g):
    """Find a fundamental cycle, or certify the entire graph is a forest."""
    parent = np.full(len(g.vertices), -1, np.intp)
    depth = np.full(len(parent), -1, np.intp)
    shortest = None
    for root in range(len(parent)):
        if depth[root] >= 0:
            continue
        depth[root] = 0
        stack = [root]
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(g.adjacency[i]):
                if depth[j] < 0:
                    parent[j], depth[j] = i, depth[i] + 1
                    stack.append(j)
                elif j != parent[i] and i != parent[j] and i < j:
                    a, b = i, j
                    path = [(i, j)]
                    while a != b:
                        if depth[a] >= depth[b]:
                            path.append((a, parent[a]))
                            a = parent[a]
                        else:
                            path.append((b, parent[b]))
                            b = parent[b]
                    if shortest is None or len(path) < len(shortest):
                        shortest = path
    return shortest


def _ring_disjunction(a, b, model, atom_count):
    rings = _cycle(a), _cycle(b)
    if bool(rings[0]) == bool(rings[1]):
        return []
    side = 0 if rings[0] else 1
    g = (a, b)[side]
    edge_ids = (model.edge_a, model.edge_b)[side][atom_count:]
    branches = []
    for i, j in rings[side]:
        directions = []
        for u, v in ((i, j), (j, i)):
            start, count = g.vertices[u, 3:5]
            directions.append(start + np.flatnonzero(g.neighbors[start:start + count, 0] == v)[0])
        branches.append(atom_count + np.flatnonzero(np.isin(edge_ids, directions)))
    return branches


def solve_model(a, b, threshold, model, atoms, best, fix):
    total = a.weight + b.weight
    limit = total if threshold is None or threshold >= total / 2 else int(2 * threshold)
    step = max(1, 2 * int(np.gcd(a.weight_gcd, b.weight_gcd)))
    cutoff = min(limit, best - step)
    incumbent = (best / 2, True) if best <= limit else (threshold, False)
    if cutoff < 0 or len(model.objective) == atoms:
        return incumbent
    coefficients = np.ones(len(model.ci), np.int8)
    for c in range(atoms):
        coefficients[model.cp[c] + 2:model.cp[c + 1]] = -1
    matrix = csc_matrix((coefficients, model.ci, model.cp), shape=(len(model.rhs), len(model.objective)))
    lo, hi = (fix > 0).astype(float), (fix >= 0).astype(float)
    obj = -model.objective.astype(np.float64)
    rhs = model.rhs
    branches = _ring_disjunction(a, b, model, atoms)
    if branches:
        # Every injection of a cycle into a forest omits at least one whole
        # edge. Prove each disjunct separately using integer dual bounds.
        for indices in branches:
            upper = hi.copy()
            upper[indices] = 0
            if np.any(lo > upper):
                continue
            lp = linprog(obj, A_ub=matrix, b_ub=rhs, bounds=np.column_stack((lo, upper)),
                         method="highs-ipm", options={"threads": 1})
            if lp.status == 2:
                continue
            if not lp.success:
                break
            scale = 1 << 20
            q = np.maximum(0, np.rint(-lp.ineqlin.marginals * scale)).astype(np.int64)
            reduced = -obj.astype(np.int64) * scale - matrix.T @ q
            bound = rhs.astype(np.int64) @ q + np.where(reduced >= 0, upper, lo).astype(np.int64) @ reduced
            if bound >= (total - cutoff) * scale:
                break
        else:
            return incumbent
        ring = np.zeros(len(obj))
        ring[np.concatenate(branches)] = 1
        matrix = vstack((matrix, ring), format="csc")
        rhs = np.append(rhs, len(branches) - 1)
    matrix = vstack((matrix, obj), format="csc")
    rhs = np.append(rhs, cutoff - total)
    integrality = np.zeros(len(obj), np.uint8)
    integrality[:atoms] = 1
    result = milp(obj, integrality=integrality, bounds=Bounds(lo, hi),
                  constraints=LinearConstraint(matrix, -np.inf, rhs),
                  options={"mip_rel_gap": 0., "threads": 1})
    if result.status == 2:
        return incumbent
    if not result.success:
        raise RuntimeError(f"HiGHS could not certify the MCES distance: {result.message}")
    return (total + round(result.fun)) / 2, True


def solve_milp(a, b, threshold, best=None, fix=None):
    def local(g):
        return Graph(g.vertices, g.neighbors, g.adjacency.ravel(), g.elements,
                     reverse_edges(g.vertices, g.neighbors), g.weight, g.weight_gcd)

    left, right = local(a), local(b)
    cols, rows, nnz, atoms = dimensions(left, right)
    model = allocate_model(cols, rows, nnz)
    fill_model(left, right, model, np.zeros(3, np.int64), np.array([cols, rows, nnz]))
    if fix is None:
        fix = np.zeros(cols, np.int8)
    return solve_model(a, b, threshold, model, atoms, a.weight + b.weight if best is None else best, fix)
