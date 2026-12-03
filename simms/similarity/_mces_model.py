# SPDX-License-Identifier: MIT
"""Block-diagonal oriented-edge relaxation in CSR and CSC incidence order.

An atom column selects a compatible vertex pair. An edge column selects two
compatible endpoint pairs in one orientation. For each selected atom, incident
edge matches form a partial bipartite matching between its two neighbor lists.
"""
from collections import namedtuple

import numpy as np
from numba import njit, prange

from ._mces_search import graph


Model = namedtuple("Model", "cp ci rp ri objective rhs initial edge_a edge_b")


@njit(cache=True)
def dimensions(a, b):
    atoms = edges = links = 0
    for i in range(len(a.atoms)):
        for j in range(len(b.atoms)):
            if a.atoms[i, 0] != b.atoms[j, 0]:
                continue
            atoms += 1
            for e in range(a.atoms[i, 3], a.atoms[i, 3] + a.atoms[i, 4]):
                active = False
                for f in range(b.atoms[j, 3], b.atoms[j, 3] + b.atoms[j, 4]):
                    if a.bonds[e, 1] == b.bonds[f, 1]:
                        active = True
                        edges += a.bonds[e, 0] > i
                links += active
            for f in range(b.atoms[j, 3], b.atoms[j, 3] + b.atoms[j, 4]):
                for e in range(a.atoms[i, 3], a.atoms[i, 3] + a.atoms[i, 4]):
                    if a.bonds[e, 1] == b.bonds[f, 1]:
                        links += 1
                        break
    return (atoms + edges, len(a.atoms) + len(b.atoms) + links,
            2 * atoms + links + 4 * edges, atoms)


@njit(parallel=True, nogil=True, cache=True)
def count_models(lib, left, right):
    counts = np.empty((len(left), 4), np.int64)
    for k in prange(len(left)):
        counts[k] = dimensions(graph(lib, left[k]), graph(lib, right[k]))
    return counts


@njit(cache=True)
def fill_model(a, b, model, offsets, end):
    n, m = len(a.atoms), len(b.atoms)
    col, row, pos = offsets[0], offsets[1], offsets[2]
    first_row = row
    xy = np.full((n, m), -1, model.cp.dtype)
    left = np.full((len(a.bonds), m), -1, model.cp.dtype)
    right = np.full((n, len(b.bonds)), -1, model.cp.dtype)
    for i in range(n):
        model.initial[row + i] = a.atoms[i, 1] * 0.5
    for j in range(m):
        model.initial[row + n + j] = b.atoms[j, 1] * 0.5
    model.rhs[row:row + n + m] = 1
    row += n + m
    for i in range(n):
        for j in range(m):
            if a.atoms[i, 0] != b.atoms[j, 0]:
                continue
            xy[i, j] = col
            model.cp[col] = pos
            model.ci[pos] = first_row + i
            model.ci[pos + 1] = first_row + n + j
            pos += 2
            for side in range(2):
                src, dst = (a, b) if side == 0 else (b, a)
                u, v = (i, j) if side == 0 else (j, i)
                for e in range(src.atoms[u, 3], src.atoms[u, 3] + src.atoms[u, 4]):
                    label = src.bonds[e, 1]
                    for f in range(dst.atoms[v, 3], dst.atoms[v, 3] + dst.atoms[v, 4]):
                        if dst.bonds[f, 1] == label:
                            if side == 0:
                                left[e, j] = row
                            else:
                                right[i, e] = row
                            model.ci[pos] = row
                            model.initial[row] = src.bonds[e, 2] * 0.5
                            pos += 1
                            row += 1
                            break
            col += 1
    for i in range(n):
        for e in range(a.atoms[i, 3], a.atoms[i, 3] + a.atoms[i, 4]):
            h = a.bonds[e, 0]
            if h <= i:
                continue
            for j in range(m):
                if xy[i, j] < 0:
                    continue
                for f in range(b.atoms[j, 3], b.atoms[j, 3] + b.atoms[j, 4]):
                    k = b.bonds[f, 0]
                    if xy[h, k] >= 0:
                        model.cp[col] = pos
                        model.ci[pos] = left[e, j]
                        model.ci[pos + 1] = right[i, f]
                        model.ci[pos + 2] = left[a.reverse[e], k]
                        model.ci[pos + 3] = right[h, b.reverse[f]]
                        model.edge_a[col], model.edge_b[col] = e, f
                        model.objective[col] = 2 * min(a.bonds[e, 2], b.bonds[f, 2])
                        pos += 4
                        col += 1
    # Counting transpose preserves column order. Every link row starts with
    # its negative atom coefficient, followed by positive edge coefficients.
    cursor = np.zeros(row - first_row, model.rp.dtype)
    for t in range(offsets[2], pos):
        cursor[model.ci[t] - first_row] += 1
    start = offsets[2]
    for r in range(len(cursor)):
        count = cursor[r]
        model.rp[first_row + r] = start
        cursor[r] = start
        start += count
    for c in range(offsets[0], col):
        stop = model.cp[c + 1] if c + 1 < col else end[2]
        for t in range(model.cp[c], stop):
            r = model.ci[t] - first_row
            model.ri[cursor[r]] = c
            cursor[r] += 1


@njit(parallel=True, nogil=True, cache=True)
def fill_models(lib, left, right, model, offsets):
    for k in prange(len(left)):
        fill_model(graph(lib, left[k]), graph(lib, right[k]), model, offsets[k], offsets[k + 1])


def allocate_model(cols, rows, nnz):
    index_type = np.int32 if max(cols, rows, nnz) <= np.iinfo(np.int32).max else np.int64
    model = Model(np.empty(cols + 1, index_type), np.empty(nnz, index_type),
                  np.empty(rows + 1, index_type), np.empty(nnz, index_type),
                  np.zeros(cols, np.float32), np.zeros(rows, np.float32),
                  np.empty(rows, np.float32), np.empty(cols, index_type), np.empty(cols, index_type))
    model.cp[-1] = model.rp[-1] = nnz
    return model


def pack_models(lib, left, right, sizes):
    offsets = np.zeros((len(left) + 1, 3), np.int64)
    np.cumsum(sizes[:, :3], axis=0, out=offsets[1:])
    model = allocate_model(*offsets[-1])
    fill_models(lib, left, right, model, offsets)
    return model, offsets
