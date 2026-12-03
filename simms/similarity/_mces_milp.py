# SPDX-License-Identifier: MIT
"""Sparse binary model for the weighted common-edge edit distance (SciPy/HiGHS)."""
from collections import defaultdict
from warnings import filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


# SciPy forwards the native threads option. Scope the warning filter to this
# module: entering/exiting catch_warnings in concurrent workers races on 3.11.
filterwarnings("ignore", message=r"Unrecognized options detected: .*'threads'.*", category=RuntimeWarning,
               module=r"^simms\.similarity\._mces_milp$")


def solve_milp(a, b, threshold):
    """Return the certified optimum, or the threshold after certified infeasibility."""
    # Eliminate the unmatched-edge variables: an edge unused by a match pays
    # its weight. A matched edge pair saves twice its smaller weight.
    total = a.weight + b.weight
    edge_a = list(zip(*np.nonzero(np.triu(a.adjacency, 1))))
    edge_b = list(zip(*np.nonzero(np.triu(b.adjacency, 1))))
    atom_vars = {}
    objective = []
    rows = defaultdict(dict)

    for i, elem in enumerate(a.elements):
        for j in np.flatnonzero(b.elements == elem):
            var = len(objective)
            atom_vars[i, j] = var
            objective.append(0)
            rows["atom_a", i][var] = rows["atom_b", j][var] = 1
    for e, (i, h) in enumerate(edge_a):
        for f, (j, k) in enumerate(edge_b):
            if not (((i, j) in atom_vars and (h, k) in atom_vars)
                    or ((i, k) in atom_vars and (h, j) in atom_vars)):
                continue
            var = len(objective)
            objective.append(-2 * int(min(a.adjacency[i, h], b.adjacency[j, k])))
            rows["edge_a", e][var] = rows["edge_b", f][var] = 1
            # Incidence consistency, aggregated by (vertex, opposite edge).
            for src in (i, h):
                row = rows["inc_a", src, f]
                row[var] = 1
                for dst in (j, k):
                    if (src, dst) in atom_vars:
                        row[atom_vars[src, dst]] = -1
            for dst in (j, k):
                row = rows["inc_b", dst, e]
                row[var] = 1
                for src in (i, h):
                    if (src, dst) in atom_vars:
                        row[atom_vars[src, dst]] = -1

    if len(objective) == len(atom_vars):
        score = total / 2
        return (score, True) if threshold is None or score <= threshold else (threshold, False)
    if threshold is not None:
        rows["limit",] = {i: c for i, c in enumerate(objective) if c}

    ri, ci, values, upper = [], [], [], []
    for r, (key, entries) in enumerate(rows.items()):
        ri.extend([r] * len(entries))
        ci.extend(entries)
        values.extend(entries.values())
        if key[0] == "limit":
            upper.append(np.floor(2 * threshold) - total)
        else:
            upper.append(0 if key[0].startswith("inc") else 1)
    matrix = csc_matrix((values, (ri, ci)), shape=(len(upper), len(objective)))
    result = milp(np.asarray(objective, float), integrality=np.ones(len(objective), np.uint8),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, -np.inf, upper),
                  options={"mip_rel_gap": 0.0, "threads": 1})
    if result.status == 2 and threshold is not None:
        return threshold, False
    if not result.success:
        raise RuntimeError(f"HiGHS could not certify the MCES distance: {result.message}")
    return (total + round(result.fun)) / 2, True
