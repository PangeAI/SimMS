# SPDX-License-Identifier: MIT
"""Thresholded weighted molecular common-edge distances on CUDA and CPU."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from operator import index

import numpy as np
import torch
from matchms import Scores
from numba import cuda
from scipy.sparse import coo_array
from tqdm import tqdm

from ..molecules import MolecularGraphs
from ..utils import get_device
from ._base import CudaSimilarity
from ._mces_engine import Engine


def _library(left, right):
    graphs, keys = [], {}

    def groups(container):
        ids = []
        for graph in container.graphs:
            if graph.key not in keys:
                keys[graph.key] = len(graphs)
                graphs.append(graph)
            ids.append(keys[graph.key])
        remap = np.array(ids + [-1], np.int32)
        axis = remap[container.index]
        grouped = defaultdict(list)
        for i, g in enumerate(axis):
            grouped[int(g)].append(i)
        return axis, grouped

    a = groups(left)
    b = a if left is right else groups(right)
    return graphs, a, b


def _coordinates(row, col, shape):
    if row is None or col is None:
        raise ValueError("idx_row and idx_col must be given together")
    row, col = np.asarray(row), np.asarray(col)
    if row.ndim != 1 or row.shape != col.shape:
        raise ValueError("idx_row and idx_col must be aligned 1D arrays")
    for axis, size in zip((row, col), shape):
        if axis.size and axis.dtype.kind not in "iu":
            raise TypeError("sparse coordinates must be integers")
        if np.any(axis < 0) or np.any(axis >= size):
            raise ValueError("sparse coordinate out of bounds")
    return zip(row, col)


class _Pairs:
    """Stream unique compound pairs and expand results back to spectrum coordinates."""

    def __init__(self, a, b, symmetric, row, col):
        (axis_a, self.left), (axis_b, self.right) = a, b
        self.requested = None
        if row is not None or col is not None:
            self.requested = defaultdict(set)
            for i, j in _coordinates(row, col, (len(axis_a), len(axis_b))):
                key = tuple(sorted((axis_a[i], axis_b[j])))
                self.requested[key].add((i, j))
                if symmetric:
                    self.requested[key].add((j, i))

    def tiles(self, size):
        if self.requested is not None:
            keys = np.asarray(list(self.requested), np.int32).reshape(-1, 2)
            for start in range(0, len(keys), size):
                yield keys[start:start + size].T
            return
        a, b = np.array(list(self.left), np.int32), np.array(list(self.right), np.int32)
        for start in range(0, len(a) * len(b), size):
            idx = np.arange(start, min(start + size, len(a) * len(b)))
            i, j = a[idx // len(b)], b[idx % len(b)]
            keep = (i <= j) | ~np.isin(i, b) | ~np.isin(j, a)
            yield i[keep], j[keep]

    def locations(self, left, right):
        if self.requested is not None:
            parts = [np.asarray(list(self.requested[i, j]), np.intp) for i, j in zip(left, right)]
            coords = np.concatenate(parts)
            yield coords[:, 0], coords[:, 1], np.repeat(np.arange(len(parts)), [len(p) for p in parts])
            return
        unique = all(len(v) == 1 for v in self.left.values()) and all(len(v) == 1 for v in self.right.values())
        for a, b, reverse in ((left, right, False), (right, left, True)):
            ids = np.arange(len(a))
            if reverse:
                ids = ids[(a != b) & np.isin(a, list(self.left)) & np.isin(b, list(self.right))]
            if not len(ids):
                continue
            if unique:
                # Dense lookup also accommodates the missing-structure sentinel via +1.
                row = np.empty(max(self.left) + 2, np.intp)
                col = np.empty(max(self.right) + 2, np.intp)
                for k, v in self.left.items():
                    row[k + 1] = v[0]
                for k, v in self.right.items():
                    col[k + 1] = v[0]
                yield row[a[ids] + 1], col[b[ids] + 1], ids
            else:
                for k in ids:
                    rows, cols = self.left[a[k]], self.right[b[k]]
                    yield np.repeat(rows, len(cols)), np.tile(cols, len(rows)), k


class CudaMyopicMCES(CudaSimilarity):
    """Weighted edge-edit distance under an injective element-preserving atom map.

    A finite threshold returns exact optima through the threshold (inclusive).
    Above it, score is the neighborhood lower bound if it rejected the pair
    and always_stronger_bound is set, otherwise the threshold. Inspect 'exact'
    to distinguish capped results, especially when filtering at the threshold.
    Set threshold=None for unrestricted exact distances. Torch output planes
    follow score_fields order. Sparse output preserves retained zero distances.
    """

    score_datatype = np.dtype([("score", np.float64), ("exact", np.bool_)])
    score_fields = score_datatype.names

    def __init__(self, threshold: float | None = 10.0, always_stronger_bound: bool = True,
                 batch_size: int = 2048, max_frames: int = 8_192, max_gpu_atoms: int = 64,
                 n_fallback_workers: int | None = None, backend: str = "cuda"):
        self.threshold = None if threshold is None else float(threshold)
        if threshold is not None and (not np.isfinite(self.threshold) or self.threshold < 0):
            raise ValueError("threshold must be nonnegative and finite, or None")
        self.always_stronger_bound = bool(always_stronger_bound)
        self.batch_size = index(batch_size)
        self.max_frames = index(max_frames)
        self.max_gpu_atoms = index(max_gpu_atoms)
        self.n_fallback_workers = None if n_fallback_workers is None else index(n_fallback_workers)
        if min(self.batch_size, self.max_frames, self.max_gpu_atoms,
               1 if n_fallback_workers is None else self.n_fallback_workers) < 1:
            raise ValueError("batch_size, max_frames, max_gpu_atoms and n_fallback_workers must be positive")
        if backend not in ("cuda", "cpu", "auto"):
            raise ValueError("backend must be 'cuda', 'cpu' or 'auto'")
        self.backend = backend
        self.device = None
        if backend != "cpu" and cuda.is_available():
            try:
                device = get_device(require_cuda=backend == "cuda")
            except RuntimeError:
                if backend == "cuda":
                    raise
                device = None
            if device == "cuda" or cuda.config.ENABLE_CUDASIM:
                self.device = device
        if backend == "cuda" and self.device is None:
            raise RuntimeError("MCES requires CUDA or NUMBA_ENABLE_CUDASIM=1")

    def pair(self, a, b):
        def single(item):
            if isinstance(item, MolecularGraphs):
                if len(item) != 1:
                    raise ValueError("pair expects one molecule per input")
                return item
            return [item]

        return self.matrix(single(a), single(b), array_type="numpy", progress_bar=False).reshape(())

    def _compute(self, left, right, fields, progress_bar, array_type, row=None, col=None,
                 predicate=None, maximum=None, only_exact=False, is_symmetric=False):
        symmetric = right is None
        same = symmetric or left is right
        left = MolecularGraphs.from_spectra(left)
        right = left if same else MolecularGraphs.from_spectra(right)
        shape = (len(left), len(right))
        graphs, a, b = _library(left, right)
        if is_symmetric and not np.array_equal(a[0], b[0]):
            raise ValueError("is_symmetric requires identical molecular axes")
        plan = _Pairs(a, b, symmetric or is_symmetric, row, col)
        dtype = np.dtype([(f, self.score_datatype[f]) for f in fields])
        sparse = array_type == "sparse"
        if sparse:
            chunks = []
        elif array_type == "torch":
            result = torch.empty((len(fields), *shape), dtype=torch.float64, device=self.device or "cpu")
        elif array_type == "scores":
            result = self._create_dense_result(*shape, fields)
        else:
            result = np.empty(shape, dtype)
        fast = self.threshold is not None and (
            only_exact or not self.always_stronger_bound or (maximum is not None and maximum < self.threshold))
        engine = Engine(graphs, self, fast, maximum) if graphs else None
        with ThreadPoolExecutor(self.n_fallback_workers) as pool, tqdm(
            desc="Scoring molecular pairs", unit="pair", disable=not progress_bar
        ) as progress:
            for left_ids, right_ids in plan.tiles(min(1 << 20, self.batch_size * 512)):
                if engine is None:
                    values, flags = np.full(len(left_ids), np.nan), np.zeros(len(left_ids), bool)
                else:
                    values, flags = engine.solve(left_ids, right_ids, pool)
                keep = np.ones(len(values), bool)
                if maximum is not None:
                    keep &= values <= maximum
                if only_exact:
                    keep &= flags
                ids = np.flatnonzero(keep)
                records = np.empty(len(ids), self.score_datatype)
                records["score"], records["exact"] = values[ids], flags[ids]
                if predicate is not None:
                    passed = np.fromiter(map(predicate, records), bool, len(records))
                    ids, records = ids[passed], records[passed]
                if len(ids):
                    for i, j, k in plan.locations(left_ids[ids], right_ids[ids]):
                        if sparse:
                            chunks.append((i, j, np.broadcast_to(records[k], i.shape)))
                        elif array_type == "torch":
                            for plane, field in enumerate(fields):
                                data = np.ascontiguousarray(records[field][k])
                                result[plane, i, j] = torch.as_tensor(data, device=self.device or "cpu",
                                                                      dtype=result.dtype)
                        else:
                            for field in fields:
                                result[field][i, j] = records[field][k]
                progress.update(len(left_ids))
        if sparse:
            if chunks:
                i, j, values = map(np.concatenate, zip(*chunks))
            else:
                i = j = np.empty(0, np.intp)
                values = np.empty(0, self.score_datatype)
            return Scores({f: coo_array((values[f], (i, j)), shape=shape) for f in fields})
        return Scores(result) if array_type == "scores" else result

    def matrix(self, left, right=None, score_fields=None, progress_bar=True, array_type="scores", *, is_symmetric=False):
        if array_type not in ("scores", "numpy", "torch"):
            raise ValueError("array_type must be 'scores', 'numpy' or 'torch'")
        return self._compute(left, right, self._fields(score_fields), progress_bar, array_type,
                             is_symmetric=is_symmetric)

    def keep_score(self, score):
        """Retain all requested distances, including exact zeros and missing values."""
        return True

    def sparse_matrix(self, left, right=None, idx_row=None, idx_col=None, score_fields=None,
                      score_filter=None, progress_bar=True, max_distance=None, exact_only=False,
                      *, is_symmetric=False):
        """Retain inclusive distance/exactness matches, then apply a full-record predicate."""
        if score_filter is None and getattr(self.keep_score, "__func__", None) is not CudaMyopicMCES.keep_score:
            score_filter = self.keep_score
        return self._compute(left, right, self._fields(score_fields), progress_bar, "sparse",
                             idx_row, idx_col, score_filter, max_distance, exact_only, is_symmetric)
