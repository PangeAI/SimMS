# SPDX-License-Identifier: MIT
"""Thresholded weighted molecular common-edge distances on CUDA."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, product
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
from ._mces_milp import solve_milp
from ._mces_search import filter_kernel, pack, solve_kernel
from .vector_similarity_functions import kernel_stream, kernel_view


@cuda.jit
def _scatter(ids, values, flags, scores, exact):
    k = cuda.grid(1)
    if k < len(ids):
        scores[ids[k]], exact[ids[k]] = values[k], flags[k]


@cuda.jit
def _retain(scores, exact, maximum, has_maximum, only_exact, ids, values, flags, count):
    k = cuda.grid(1)
    if k < len(scores):
        if (not has_maximum or scores[k] <= maximum) and (not only_exact or exact[k]):
            slot = cuda.atomic.add(count, 0, 1)
            ids[slot], values[slot], flags[slot] = k, scores[k], exact[k]


def _launch(n):
    threads = 32
    return (n + threads - 1) // threads, threads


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

    def __iter__(self):
        if self.requested is not None:
            yield from self.requested
            return
        for i in self.left:
            for j in self.right:
                if i > j and j in self.left and i in self.right:
                    continue
                yield i, j

    def batches(self, graphs, batch_size):
        def split(tile):
            width = max((len(graphs[g].elements) for i, j in tile if i >= 0 and j >= 0 and i != j
                         for g in (i, j)), default=1)
            # Bound concurrent LAP scratch without penalizing unrelated small pairs.
            if len(tile) > 1 and len(tile) * 4 * width * width > (64 << 20):
                mid = len(tile) // 2
                yield from split(tile[:mid])
                yield from split(tile[mid:])
            else:
                yield tile, width

        pairs = iter(self)
        while tile := list(islice(pairs, batch_size)):
            yield from split(tile)

    def expand(self, tile, ids, records, predicate):
        for k, pair_id in enumerate(ids):
            if predicate is None or predicate(records[k]):
                for i, j in self.locations(tile[pair_id]):
                    yield i, j, k

    def locations(self, pair):
        if self.requested is not None:
            yield from self.requested[pair]
            return
        i, j = pair
        yield from product(self.left[i], self.right[j])
        if i != j and j in self.left and i in self.right:
            yield from product(self.left[j], self.right[i])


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
                 batch_size: int = 2048, max_frames: int = 50_000, max_gpu_atoms: int = 64,
                 n_fallback_workers: int | None = None):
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
        self.device = get_device(require_cuda=True)
        if not cuda.is_available():
            raise RuntimeError("MCES requires CUDA or NUMBA_ENABLE_CUDASIM=1")

    def pair(self, a, b):
        def single(item):
            if isinstance(item, MolecularGraphs):
                if len(item) != 1:
                    raise ValueError("pair expects one molecule per input")
                return item
            return [item]

        return self.matrix(single(a), single(b), array_type="numpy", progress_bar=False).reshape(())

    @staticmethod
    def _upload(arrays):
        return tuple(cuda.to_device(arr) for arr in arrays)

    def _solve(self, library, graphs, pairs, width, pool, maximum, only_exact, device_output):
        n = len(pairs)
        meta, vertices, adjacency, neighbors = library
        device_pairs = cuda.to_device(np.asarray(pairs, np.int32))
        work = cuda.device_array((n, 7, width + 1), np.int32)
        costs = cuda.device_array((n, width, width), np.int32)
        seeds = cuda.device_array((n, 3, width), np.int32)
        lower = cuda.device_array(n, np.int32)
        stream = kernel_stream(self.device) if device_output else 0
        if device_output:
            planes = (torch.empty(n, device=self.device, dtype=torch.float64),
                      torch.empty(n, device=self.device, dtype=torch.bool))
            scores, exact = map(kernel_view, planes)
        else:
            scores, exact = cuda.device_array(n, np.float64), cuda.device_array(n, np.bool_)
        pending = cuda.device_array(n, np.int32)
        count = cuda.to_device(np.zeros(1, np.int32))
        threshold = np.inf if self.threshold is None else self.threshold
        blocks, threads = _launch(n)
        filter_kernel[blocks, threads, stream](meta, vertices, neighbors, device_pairs, threshold * 2,
                                  self.always_stronger_bound, costs, work, seeds, lower)
        lanes = 1 if cuda.config.ENABLE_CUDASIM else 32
        solve_kernel[n, lanes, stream](
            meta, vertices, adjacency, neighbors, device_pairs, threshold, self.always_stronger_bound,
            self.max_gpu_atoms, self.max_frames, lower, seeds, work, scores, exact, pending, count,
        )
        if stream:
            stream.synchronize()
        size = int(count.copy_to_host()[0])
        if size:
            ids = pending[:size].copy_to_host()

            def solve(k):
                i, j = pairs[k]
                return solve_milp(graphs[i], graphs[j], self.threshold)

            values, flags = zip(*pool.map(solve, ids))
            blocks, threads = _launch(size)
            _scatter[blocks, threads, stream](pending[:size], cuda.to_device(np.array(values, np.float64)),
                                    cuda.to_device(np.array(flags, bool)), scores, exact)
        if device_output:
            return range(n), *planes
        if maximum is None and not only_exact:
            return range(n), scores.copy_to_host(), exact.copy_to_host()
        count.copy_to_device(np.zeros(1, np.int32))
        values = cuda.device_array_like(scores)
        flags = cuda.device_array_like(exact)
        _retain[_launch(n)](scores, exact, 0. if maximum is None else float(maximum),
                            maximum is not None, only_exact, pending, values, flags, count)
        size = int(count.copy_to_host()[0])
        return (pending[:size].copy_to_host(), values[:size].copy_to_host(), flags[:size].copy_to_host())

    def _compute(self, left, right, fields, progress_bar, array_type, row=None, col=None,
                 predicate=None, maximum=None, only_exact=False):
        symmetric = right is None
        same = symmetric or left is right
        left = MolecularGraphs.from_spectra(left)
        right = left if same else MolecularGraphs.from_spectra(right)
        shape = (len(left), len(right))
        graphs, a, b = _library(left, right)
        plan = _Pairs(a, b, symmetric, row, col)
        dtype = np.dtype([(f, self.score_datatype[f]) for f in fields])
        sparse = array_type == "sparse"
        if sparse:
            chunks = []
        elif array_type == "torch":
            result = torch.empty((len(fields), *shape), dtype=torch.float64, device=self.device)
        elif array_type == "scores":
            result = self._create_dense_result(*shape, fields)
        else:
            result = np.empty(shape, dtype)
        if graphs:
            library = self._upload(pack(graphs))
        else:
            # Sentinel-only pairs leave the kernels before graph access.
            library = tuple(cuda.to_device(arr) for arr in
                            (np.zeros((1, 5), np.int64), np.empty((0, 5), np.int32),
                             np.empty(0, np.uint8), np.empty((0, 3), np.int32)))
        with ThreadPoolExecutor(self.n_fallback_workers) as pool, tqdm(
            desc="Scoring molecular pairs", unit="pair", disable=not progress_bar
        ) as progress:
            for tile, width in plan.batches(graphs, self.batch_size):
                ids, values, flags = self._solve(library, graphs, tile, width, pool, maximum,
                                                 only_exact, array_type == "torch")
                if array_type == "torch":
                    records = {"score": values, "exact": flags}
                else:
                    records = np.empty(len(values), self.score_datatype)
                    records["score"], records["exact"] = values, flags
                locations = plan.expand(tile, ids, records, predicate)
                while block := list(islice(locations, max(len(tile), 4096))):
                    i, j, k = np.asarray(block, np.intp).T
                    if sparse:
                        chunks.append((i, j, records[k]))
                    elif array_type == "torch":
                        i, j, k = (torch.as_tensor(x, device=self.device) for x in (i, j, k))
                        for p, field in enumerate(fields):
                            result[p, i, j] = records[field][k].to(result.dtype)
                    else:
                        for field in fields:
                            result[field][i, j] = records[field][k]
                progress.update(len(tile))
        if sparse:
            if chunks:
                i, j, values = map(np.concatenate, zip(*chunks))
            else:
                i = j = np.empty(0, np.intp)
                values = np.empty(0, self.score_datatype)
            return Scores({f: coo_array((values[f], (i, j)), shape=shape) for f in fields})
        return Scores(result) if array_type == "scores" else result

    def matrix(self, left, right=None, score_fields=None, progress_bar=True, array_type="scores"):
        if array_type not in ("scores", "numpy", "torch"):
            raise ValueError("array_type must be 'scores', 'numpy' or 'torch'")
        return self._compute(left, right, self._fields(score_fields), progress_bar, array_type)

    def keep_score(self, score):
        """Retain all requested distances, including exact zeros and missing values."""
        return True

    def sparse_matrix(self, left, right=None, idx_row=None, idx_col=None, score_fields=None,
                      score_filter=None, progress_bar=True, max_distance=None, exact_only=False):
        """Retain inclusive distance/exactness matches, then apply a full-record predicate."""
        if score_filter is None and getattr(self.keep_score, "__func__", None) is not CudaMyopicMCES.keep_score:
            score_filter = self.keep_score
        return self._compute(left, right, self._fields(score_fields), progress_bar, "sparse",
                             idx_row, idx_col, score_filter, max_distance, exact_only)
