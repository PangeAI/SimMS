"""Bounded CUDA tiles for scalar vector scores and matchms output containers."""

import numpy as np
import torch
from matchms import Scores
from numba import cuda
from scipy import sparse
from tqdm import tqdm

from ..utils import get_device
from ._base import CudaSimilarity


def tile_slices(shape, batch_size, symmetric, requested, progress_bar):
    starts = range(0, shape[0], batch_size) if requested is None else sorted(requested)
    for r in tqdm(starts, desc="Scoring reference batches", disable=not progress_bar):
        rows = slice(r, min(r + batch_size, shape[0]))
        columns = (
            range(r if symmetric else 0, shape[1], batch_size) if requested is None else sorted(requested[r])
        )
        for c in columns:
            cols = slice(c, min(c + batch_size, shape[1]))
            positions = None if requested is None else np.asarray(requested[r][c], dtype=np.intp)
            yield rows, cols, positions


def kernel_view(tensor):
    if cuda.config.ENABLE_CUDASIM:
        return tensor.numpy()
    return cuda.as_cuda_array(tensor, sync=False)


def kernel_stream(device):
    if cuda.config.ENABLE_CUDASIM:
        return 0
    return cuda.external_stream(torch.cuda.current_stream(device).cuda_stream)


@cuda.jit
def _count_overlap(left, right, dice, result):
    # Adjacent lanes read adjacent features of the transposed query tile.
    j, i = cuda.grid(2)
    if i >= left.shape[0] or j >= right.shape[1]:
        return
    common = 0.0
    union = 0.0
    for k in range(left.shape[1]):
        x, y = left[i, k], right[k, j]
        common += min(x, y)
        union += max(x, y)
    if dice:
        result[i, j] = 2 * common / (common + union) if union else 0.0
    else:
        result[i, j] = common / union if union else 1.0


def _similarity_tile(left, right, metric):
    if metric == "euclidean":
        return -torch.cdist(left, right, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    if metric == "cosine":
        norms = left.norm(dim=1)[:, None] * right.norm(dim=1)
        return torch.where(norms != 0, (left @ right.T) / norms, 0.0)

    binary = ((left == 0) | (left == 1)).all() & ((right == 0) | (right == 1)).all()
    if binary:
        common = left @ right.T
        total = left.sum(dim=1)[:, None] + right.sum(dim=1)
        if metric == "dice":
            return torch.where(total != 0, 2 * common / total, 0.0)
        union = total - common
        return torch.where(union != 0, common / union, 1.0)

    result = left.new_empty((len(left), len(right)))
    query_columns = right.T.contiguous()
    blocks = ((len(right) + 15) // 16, (len(left) + 7) // 8)
    if left.device.type == "cuda" or cuda.config.ENABLE_CUDASIM:
        _count_overlap[blocks, (16, 8), kernel_stream(left.device)](
            kernel_view(left), kernel_view(query_columns), metric == "dice", kernel_view(result)
        )
    else:
        for i, row in enumerate(left):
            common = torch.minimum(row, right).sum(dim=1)
            union = torch.maximum(row, right).sum(dim=1)
            if metric == "dice":
                result[i] = torch.where(union != 0, 2 * common / (union + common), 0.0)
            else:
                result[i] = torch.where(union != 0, common / union, 1.0)
    return result


def _compact_csr(left, right):
    """Drop globally empty columns before densifying tiles of unfolded fingerprints."""
    if not (sparse.issparse(left) and sparse.issparse(right)):
        return left, right
    columns = np.union1d(left.indices, right.indices) if left is not right else np.unique(left.indices)

    def compact(data):
        return sparse.csr_matrix(
            (data.data, np.searchsorted(columns, data.indices), data.indptr),
            shape=(data.shape[0], len(columns)),
        )

    a = compact(left)
    return a, a if left is right else compact(right)


class _TiledVectorSimilarity(CudaSimilarity):
    """Scalar Scores and NumPy outputs live on the host. Torch returns a 2D device tensor."""

    is_commutative = True
    score_fields = ("score",)
    score_datatype = np.float64

    def _configure_tiles(self, batch_size, precision):
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        self.batch_size = int(batch_size)
        self.precision = precision
        self.score_datatype = np.dtype(precision)

    @property
    def device(self):
        return get_device()

    def _score_tile(self, left, right):
        return _similarity_tile(left, right, self._metric)

    def _vector_tiles(self, left, right, symmetric, requested, progress_bar):
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
            raise ValueError("Expected two 2D arrays with the same number of features")
        left, right = _compact_csr(left, right)
        shape = left.shape[0], right.shape[0]
        previous = None

        def upload(data, rows):
            batch = data[rows]
            if sparse.issparse(batch):
                batch = batch.toarray()
            if isinstance(batch, np.ndarray) and any(stride < 0 for stride in batch.strides):
                batch = np.ascontiguousarray(batch)
            return torch.as_tensor(batch, device=self.device, dtype=getattr(torch, self.precision)).detach()

        for rows, cols, positions in tile_slices(shape, self.batch_size, symmetric, requested, progress_bar):
            if rows != previous:
                a = upload(left, rows)
                previous = rows
            b = a if left is right and rows == cols else upload(right, cols)
            yield rows, cols, positions, self._score_tile(a, b)

    def _dense_vectors(self, left, right, symmetric, array_type, progress_bar):
        shape = (left.shape[0], right.shape[0])
        if array_type == "torch":
            result = torch.empty(shape, device=self.device, dtype=getattr(torch, self.precision))
        elif array_type in ("numpy", "scores"):
            result = np.empty(shape, dtype=self.score_datatype)
        else:
            raise ValueError("array_type must be 'scores', 'numpy' or 'torch'")
        for rows, cols, _, tile in self._vector_tiles(left, right, symmetric, None, progress_bar):
            values = tile if array_type == "torch" else tile.cpu().numpy()
            result[rows, cols] = values
            if symmetric and rows != cols:
                result[cols, rows] = values.T
        return Scores({"score": result}) if array_type == "scores" else result

    def matrix(self, spectra_1, spectra_2=None, score_fields=None, progress_bar=True, array_type="scores"):
        self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        return self._dense_vectors(left, right, symmetric, array_type, progress_bar)

    def sparse_matrix(
        self,
        spectra_1,
        spectra_2=None,
        idx_row=None,
        idx_col=None,
        score_fields=None,
        score_filter=None,
        progress_bar=True,
    ):
        fields = self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        shape = left.shape[0], right.shape[0]
        requested = self._coordinate_tiles(idx_row, idx_col, shape, symmetric)
        rows, cols, values = [], [], []
        for rs, cs, positions, tile in self._vector_tiles(left, right, symmetric, requested, progress_bar):
            if positions is None:
                positions = np.arange(tile.numel())
            i, j = np.divmod(positions, tile.shape[1])
            data = tile.flatten()[torch.as_tensor(positions, device=tile.device)].cpu().numpy()
            i, j = rs.start + i, cs.start + j
            if symmetric and rs == cs:
                upper = i <= j
                i, j, data = i[upper], j[upper], data[upper]
            if score_filter is None and type(self).keep_score is CudaSimilarity.keep_score:
                keep = data != 0
            else:
                predicate = self.keep_score if score_filter is None else score_filter
                keep = np.fromiter(map(predicate, data), bool, count=len(data))
            i, j, data = i[keep], j[keep], data[keep]
            rows.append(i)
            cols.append(j)
            values.append(data)
            if symmetric:
                off = i != j
                rows.append(j[off])
                cols.append(i[off])
                values.append(data[off])

        def join(parts, dtype):
            return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

        return Scores(
            self._build_sparse_result(
                join(rows, int), join(cols, int), join(values, self.score_datatype), shape, fields
            )
        )


def _raw_matrix(references, queries, metric, batch_size, precision):
    scorer = _TiledVectorSimilarity()
    scorer._configure_tiles(batch_size, precision)
    scorer._metric = metric
    a = references if hasattr(references, "shape") else np.asarray(references)
    b = queries if hasattr(queries, "shape") else np.asarray(queries)
    return scorer._dense_vectors(a, b, False, "numpy", False)


def jaccard_similarity_matrix(references, queries, batch_size=2048, precision="float64"):
    return _raw_matrix(references, queries, "tanimoto", batch_size, precision)


def dice_similarity_matrix(references, queries, batch_size=2048, precision="float64"):
    return _raw_matrix(references, queries, "dice", batch_size, precision)


def cosine_similarity_matrix(references, queries, batch_size=2048, precision="float64"):
    return _raw_matrix(references, queries, "cosine", batch_size, precision)


def euclidean_similarity_matrix(references, queries, batch_size=2048, precision="float64"):
    return _raw_matrix(references, queries, "euclidean", batch_size, precision)
