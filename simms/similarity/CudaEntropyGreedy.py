"""Tile-streamed, one-to-one spectral entropy similarity on CUDA."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from matchms import Scores, SpectraCollection
from matchms.similarity.entropy_greedy import (
    EntropyGreedy,
    _entropy_fragment_similarity_greedy,
    _entropy_neutral_loss_similarity_greedy,
)
from matchms.similarity.flash_utils import _clean_and_weight
from matchms.similarity.base_similarity import BaseSimilarityWithSparse
from numba import cuda
from tqdm import tqdm

from ..peaks import _spectrum_rows
from ..utils import get_device
from ._base import CudaSimilarity
from .CudaCosineGreedy import _positive_int, _scratch_size
from .spectrum_similarity_functions import ENTROPY_HYBRID_CAP, entropy_kernel


@dataclass
class _Prepared:
    # Each packed peak holds its m/z, half-normalized intensity p, and p*log2(p).
    peaks: np.ndarray
    offsets: np.ndarray
    precursor: np.ndarray

    def __len__(self):
        return len(self.precursor)

    def row(self, i):
        return self.peaks[self.offsets[i]:self.offsets[i + 1]]

    def batch(self, rows, device):
        offsets = self.offsets[rows.start:rows.stop + 1]
        arrays = self.peaks[offsets[0]:offsets[-1]], offsets - offsets[0], self.precursor[rows]
        return tuple(torch.as_tensor(a, device=device) for a in arrays), int(np.diff(offsets).max())


class CudaEntropyGreedy(CudaSimilarity, EntropyGreedy):
    """Li spectral entropy with matchms preprocessing and greedy matching order.

    Set weighted=False to normalize intensities without Li weighting. batch_size
    bounds each tile axis. NumPy and Torch outputs are scalar score matrices of
    shape (references, queries). Only hybrid matching needs used-peak scratch.
    """

    score_datatype = np.dtype(np.float64)
    score_fields = ("score",)

    def __init__(
        self,
        matching_mode="fragment",
        tolerance=0.01,
        use_ppm=False,
        remove_precursor=True,
        offset_to_precursor=-1.6,
        noise_cutoff=0.01,
        merge_within=0.0,
        dtype=np.float64,
        weighted: bool = True,
        batch_size=2048,
    ):
        super().__init__(matching_mode, tolerance, use_ppm, remove_precursor, offset_to_precursor,
                         noise_cutoff, merge_within, dtype)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("dtype must be float32 or float64")
        self.weighted = weighted
        self.batch_size = _positive_int("batch_size", batch_size)

    def to_dict(self):
        return {**super().to_dict(), "dtype": self.dtype.name}

    def _pack(self, spectra):
        arrays, offsets, precursors = [], [0], []
        for mz, intensities, precursor in _spectrum_rows(spectra):
            # SpectraCollection drops pandas missing metadata when reconstructing a row.
            if isinstance(spectra, SpectraCollection) and pd.isna(precursor):
                precursor = None
            peaks = _clean_and_weight(
                np.column_stack((mz, intensities)), precursor,
                remove_precursor=self.remove_precursor, offset_to_precursor=self.offset_to_precursor,
                noise_cutoff=self.noise_cutoff, normalize_to_half=True, merge_within_da=self.merge_within,
                weighing_type="entropy" if self.weighted else "cosine", dtype=self.dtype,
            )
            # EntropyGreedy promotes each preprocessed value to Python float before scoring.
            p = peaks[:, 1].astype(np.float64, copy=False)
            h = np.zeros_like(p)
            positive = p > 0
            h[positive] = p[positive] * np.log2(p[positive])
            arrays.append(np.column_stack((peaks, h)))
            offsets.append(offsets[-1] + len(peaks))
            precursors.append(np.nan if precursor is None else float(precursor))
        return _Prepared(np.concatenate(arrays) if arrays else np.empty((0, 3)),
                         np.asarray(offsets, dtype=np.int64), np.asarray(precursors, dtype=np.float64))

    def _inputs(self, spectra_1, spectra_2):
        left = self._pack(spectra_1)
        right = left if spectra_2 is None or spectra_1 is spectra_2 else self._pack(spectra_2)
        return left, right, spectra_2 is None

    def _recover_hybrid(self, left, right, i, j):
        # Only reached for hybrid pairs with both precursors and oversized bitsets.
        a, b = left.row(i), right.row(j)
        used = dict(used_1=np.zeros(len(a), dtype=bool), used_2=np.zeros(len(b), dtype=bool))
        score = _entropy_fragment_similarity_greedy(a, b, self.tolerance, self.use_ppm, **used)
        return score + _entropy_neutral_loss_similarity_greedy(
            a, b, left.precursor[i], right.precursor[j], self.tolerance, self.use_ppm, **used,
        )

    def _tiles(self, left, right, symmetric, requested, progress_bar):
        if not len(right):
            return
        batch, device = self.batch_size, get_device(require_cuda=True)
        starts = range(0, len(left), batch) if requested is None else sorted(requested)
        if cuda.config.ENABLE_CUDASIM:
            view, stream = torch.Tensor.numpy, 0
        else:
            def view(tensor):
                return cuda.as_cuda_array(tensor, sync=False)
            stream = cuda.external_stream(torch.cuda.current_stream().cuda_stream)

        for r in tqdm(starts, desc="Scoring reference batches", disable=not progress_bar):
            rows = slice(r, min(r + batch, len(left)))
            rbatch = left.batch(rows, device)
            columns = range(r if symmetric else 0, len(right), batch) if requested is None else sorted(requested[r])
            for c in columns:
                cols = slice(c, min(c + batch, len(right)))
                qbatch = rbatch if left is right and r == c else right.batch(cols, device)
                max_peaks = max(rbatch[1], qbatch[1])
                words = 1
                if self.matching_mode == "hybrid":
                    words = _scratch_size((min(max_peaks, ENTROPY_HYBRID_CAP) + 31) // 32)
                positions = None if requested is None else np.asarray(requested[r][c], dtype=np.intp)
                width = cols.stop - c
                count = (rows.stop - r) * width if positions is None else len(positions)
                indices = torch.as_tensor([] if positions is None else positions, dtype=torch.int64, device=device)
                result = torch.empty(count, dtype=getattr(torch, self.dtype.name), device=device)
                diagonal = symmetric and r == c and positions is None
                threads = min(128, count)
                kernel = entropy_kernel(self.matching_mode, words)
                kernel[(count + threads - 1) // threads, threads, stream](
                    *map(view, rbatch[0]), *map(view, qbatch[0]), view(indices), self.tolerance,
                    self.use_ppm, diagonal, view(result),
                )
                if self.matching_mode == "hybrid" and max_peaks > ENTROPY_HYBRID_CAP:
                    failed = torch.nonzero(torch.isneginf(result)).flatten().cpu().numpy()
                    for k in failed:
                        i, j = divmod(k if positions is None else positions[k], width)
                        if diagonal and i > j:
                            continue
                        value = self._recover_hybrid(left, right, r + i, c + j)
                        result[k] = value
                        if diagonal:
                            result[j * width + i] = value
                yield rows, cols, positions, result

    def matrix(self, spectra_1, spectra_2=None, score_fields=None, progress_bar=True, array_type="scores"):
        self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        shape = (len(left), len(right))
        if array_type == "torch":
            result = torch.empty(shape, dtype=getattr(torch, self.dtype.name), device=get_device(require_cuda=True))
        elif array_type in ("numpy", "scores"):
            result = np.empty(shape, dtype=self.dtype)
        else:
            raise ValueError("array_type must be 'scores', 'numpy' or 'torch'")
        for rows, cols, _, tile in self._tiles(left, right, symmetric, None, progress_bar):
            tile = tile.reshape(rows.stop - rows.start, cols.stop - cols.start)
            if array_type != "torch":
                tile = tile.cpu().numpy()
            result[rows, cols] = tile
            if symmetric and rows.start != cols.start:
                result[cols, rows] = tile.T
        return Scores({"score": result}) if array_type == "scores" else result

    def sparse_matrix(self, spectra_1, spectra_2=None, idx_row=None, idx_col=None,
                      score_fields=None, score_filter=None, progress_bar=True):
        fields = self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        shape = (len(left), len(right))
        requested = self._coordinate_tiles(idx_row, idx_col, shape, symmetric)
        chunks = []
        for rows, cols, positions, tile in self._tiles(left, right, symmetric, requested, progress_bar):
            scores = tile.cpu().numpy()
            width = cols.stop - cols.start
            if positions is None:
                if symmetric and rows.start == cols.start:
                    i, j = np.triu_indices(width)
                    scores = scores[i * width + j]
                    positions = i * width + j
                else:
                    positions = np.arange(len(scores))
            if score_filter is None and type(self).keep_score is BaseSimilarityWithSparse.keep_score:
                keep = scores != 0
            else:
                keep = np.fromiter((self._should_keep(np.asarray(v), score_filter) for v in scores),
                                   dtype=bool, count=len(scores))
            if keep.any():
                i, j = np.divmod(positions[keep], width)
                i, j, values = i + rows.start, j + cols.start, scores[keep]
                chunks.append((i, j, values))
                if symmetric:
                    off = i != j
                    chunks.append((j[off], i[off], values[off]))
        if chunks:
            rows, cols, values = map(np.concatenate, zip(*chunks))
        else:
            rows = cols = np.empty(0, dtype=np.intp)
            values = np.empty(0, dtype=self.dtype)
        return Scores(self._build_sparse_result(rows, cols, values, shape, fields))
