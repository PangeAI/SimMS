"""CUDA linear cosine scoring on SIRIUS-merged peaks."""

import logging
from operator import mul
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from matchms.similarity._precursor_validation import get_valid_precursor_mz
from matchms.similarity.cosine_linear_functions import _weighted_products, sirius_merge_close_peaks
from matchms.similarity.spectrum_similarity_functions import _preprocess_peak_array
from numba import cuda, int16, njit
from numba.cuda import libdevice

from ..peaks import PeakArrays, _spectrum_rows
from ..utils import get_device
from ._base import CudaSimilarity
from .vector_similarity_functions import kernel_stream, kernel_view, tile_slices


_LOGGER = logging.getLogger("matchms")
_WORKSPACE_WIDTH = 2048


@dataclass
class _Prepared:
    mz: np.ndarray
    weights: np.ndarray
    offsets: np.ndarray
    norms: np.ndarray
    precursors: np.ndarray

    def __len__(self):
        return len(self.norms)

    def batch(self, rows, device, width_limit):
        offsets = self.offsets[rows.start : rows.stop + 1]
        peaks = slice(offsets[0], offsets[-1])
        mz, weights = self.mz[peaks], self.weights[peaks]
        offsets = offsets - offsets[0]
        lengths = np.diff(offsets)
        if width_limit is not None and np.any(lengths > width_limit):
            # Oversized rows are scored exclusively on the CPU. Keep empty
            # slots for their row indices without staging their peaks on CUDA.
            keep = lengths <= width_limit
            active = np.repeat(keep, lengths)
            mz, weights = mz[active], weights[active]
            offsets = np.r_[0, np.cumsum(np.where(keep, lengths, 0))]
        arrays = (mz, weights, offsets, self.norms[rows], self.precursors[rows])
        return tuple(torch.as_tensor(a, device=device) for a in arrays)

    def peak_slice(self, index):
        return slice(self.offsets[index], self.offsets[index + 1])


# matchms rounds each product before adding it. Prevent CUDA from fusing
# that multiplication into the sum or into a modified-cosine DP comparison.
_device_product = mul if cuda.config.ENABLE_CUDASIM else libdevice.dmul_rn


@cuda.jit(device=True)
def _direct_score(mz1, w1, mz2, w2, tolerance):
    i = j = matches = 0
    total = 0.0
    while i < mz1.size and j < mz2.size:
        diff = mz1[i] - mz2[j]
        if abs(diff) <= tolerance:
            total += _device_product(w1[i], w2[j])
            matches += 1
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    return total, matches


def _make_modified_score(product):
    def _modified_score(mz1, w1, mz2, w2, precursor1, precursor2, tolerance, partners):
        """Return unnormalized weight and count. Both GPU and CPU use this traversal."""
        n1, n2 = mz1.size, mz2.size
        for node in range(n1 + n2):
            partners[0, node] = -1
            partners[1, node] = -1

        for kind in range(2):
            if kind == 1 and abs(precursor1 - precursor2) <= tolerance:
                break
            offset1 = precursor1 if kind else 0.0
            offset2 = precursor2 if kind else 0.0
            j = 0
            for i in range(n1):
                center = mz1[i] - offset1
                while j < n2 and mz2[j] - offset2 < center - tolerance:
                    j += 1
                if j < n2 and mz2[j] - offset2 <= center + tolerance:
                    other = n1 + j
                    if kind == 0 or partners[0, i] != other:
                        partners[kind, i] = other
                        partners[kind, other] = i
                    j += 1

        total = 0.0
        matches = 0
        for start in range(n1 + n2):
            if (partners[0, start] >= 0) == (partners[1, start] >= 0):
                continue
            # Only endpoints have degree one. Removing each traversed edge leaves
            # the next edge unambiguous and consumes the whole component.
            node = start
            prev2 = prev = 0.0
            sum2 = accumulated = total
            count2 = count = 0
            while True:
                kind = 0 if partners[0, node] >= 0 else 1
                other = partners[kind, node]
                if other < 0:
                    break
                partners[kind, node] = -1
                partners[kind, other] = -1
                if node < n1:
                    benefit = product(w1[node], w2[other - n1])
                else:
                    benefit = product(w1[other], w2[node - n1])
                # Upstream backtracking takes the last edge on ties. Carrying the
                # winning count alongside its weight avoids storing the DP table.
                take = prev2 + benefit
                if node == start or take >= prev:
                    best, best_count = take, count2 + (benefit != 0.0)
                    # Keep the global summation order of matchms backtracking.
                    best_sum = sum2 + benefit
                else:
                    best, best_count = prev, count
                    best_sum = accumulated
                prev2, prev = prev, best
                count2, count = count, best_count
                sum2, accumulated = accumulated, best_sum
                node = other
            total = accumulated
            matches += count
        return total, matches

    return _modified_score


_modified_device = cuda.jit(device=True)(_make_modified_score(_device_product))
_modified_host = njit(_make_modified_score(mul))


@lru_cache(maxsize=None)
def _kernel(modified, width):
    workspace_shape = (2, 2 * width)

    # Specialize local storage to the merged batch width. The direct kernel
    # needs only its two cursors regardless of spectrum length.
    @cuda.jit
    def run(
        mz1,
        w1,
        offsets1,
        norms1,
        pre1,
        mz2,
        w2,
        offsets2,
        norms2,
        pre2,
        tolerance,
        positions,
        diagonal,
        result,
    ):
        k = cuda.grid(1)
        if k >= result.shape[1]:
            return
        pos = positions[k] if positions.size else k
        i, j = pos // norms2.size, pos % norms2.size
        if diagonal and i > j:
            return
        a, b = offsets1[i], offsets1[i + 1]
        c, d = offsets2[j], offsets2[j + 1]
        score = 0.0
        matches = 0
        if a < b and c < d and not (norms1[i] <= 1e-12 or norms2[j] <= 1e-12):
            if modified:
                partners = cuda.local.array(workspace_shape, int16)
                score, matches = _modified_device(
                    mz1[a:b], w1[a:b], mz2[c:d], w2[c:d], pre1[i], pre2[j], tolerance, partners
                )
            else:
                score, matches = _direct_score(mz1[a:b], w1[a:b], mz2[c:d], w2[c:d], tolerance)
            score /= norms1[i] * norms2[j]
        result[0, k], result[1, k] = score, matches
        if diagonal and i != j:
            mirror = j * norms2.size + i
            result[0, mirror], result[1, mirror] = score, matches

    return run


class CudaCosineLinear(CudaSimilarity):
    """Linear-time direct cosine. Merge and weight each input spectrum once per call."""

    is_commutative = True
    modified = False

    def __init__(
        self,
        tolerance=0.01,
        mz_power=0.0,
        intensity_power=1.0,
        noise_cutoff=0.01,
        remove_precursor=False,
        offset_to_precursor=-1.6,
        *,
        batch_size=2048,
        precision="float64",
    ):
        self.tolerance = tolerance
        self.mz_power = mz_power
        self.intensity_power = intensity_power
        self.noise_cutoff = noise_cutoff
        self.remove_precursor = remove_precursor
        self.offset_to_precursor = offset_to_precursor
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        self.batch_size = int(batch_size)
        self.precision = precision

    @property
    def device(self):
        return get_device(require_cuda=True)

    def _prepare(self, data):
        masses, weights, norms, precursors = [], [], [], []
        offsets = [0]
        for mz, intensity, precursor in _spectrum_rows(data):
            if self.modified or self.remove_precursor:
                precursor = get_valid_precursor_mz({"precursor_mz": precursor}, _LOGGER)
            else:
                precursor = 0.0
            peaks = _preprocess_peak_array(
                np.column_stack((mz, intensity)),
                precursor_mz=precursor,
                remove_precursor=self.remove_precursor,
                offset_to_precursor=self.offset_to_precursor,
                noise_cutoff=self.noise_cutoff,
            )
            merged = sirius_merge_close_peaks(peaks.astype(np.float64, copy=False), self.tolerance)
            products, norm = _weighted_products(merged, self.mz_power, self.intensity_power)
            masses.append(merged[:, 0])
            weights.append(products)
            norms.append(norm)
            precursors.append(precursor)
            offsets.append(offsets[-1] + len(products))
        return _Prepared(
            np.concatenate(masses) if masses else np.empty(0),
            np.concatenate(weights) if weights else np.empty(0),
            np.asarray(offsets),
            np.asarray(norms),
            np.asarray(precursors, dtype=np.float64),
        )

    def _inputs(self, spectra_1, spectra_2):
        left = self._prepare(spectra_1)
        right = left if spectra_2 is None or spectra_1 is spectra_2 else self._prepare(spectra_2)
        return left, right, spectra_2 is None

    def pair(self, spectrum_1, spectrum_2):
        a = spectrum_1 if isinstance(spectrum_1, PeakArrays) else [spectrum_1]
        b = spectrum_2 if isinstance(spectrum_2, PeakArrays) else [spectrum_2]
        if len(a) != 1 or len(b) != 1:
            raise ValueError("pair expects one spectrum per input")
        return self.matrix(a, b, array_type="numpy", progress_bar=False).reshape(())

    def _recover(self, left, right, i, j):
        if left.norms[i] <= 1e-12 or right.norms[j] <= 1e-12:
            return 0.0, 0
        a, b = left.peak_slice(i), right.peak_slice(j)
        partners = np.empty((2, a.stop - a.start + b.stop - b.start), dtype=np.intp)
        total, matches = _modified_host(
            left.mz[a],
            left.weights[a],
            right.mz[b],
            right.weights[b],
            left.precursors[i],
            right.precursors[j],
            self.tolerance,
            partners,
        )
        return total / (left.norms[i] * right.norms[j]), matches

    def _tiles(self, left, right, symmetric, requested, progress_bar):
        previous = None
        limit = _WORKSPACE_WIDTH if self.modified else None
        lengths1, lengths2 = np.diff(left.offsets), np.diff(right.offsets)
        for rows, cols, positions in tile_slices(
            (len(left), len(right)), self.batch_size, symmetric, requested, progress_bar
        ):
            if previous != rows:
                a = left.batch(rows, self.device, limit)
                previous = rows
            b = a if left is right and rows == cols else right.batch(cols, self.device, limit)
            nr, nc = rows.stop - rows.start, cols.stop - cols.start
            count = nr * nc if positions is None else len(positions)
            indices = torch.as_tensor(
                [] if positions is None else positions, device=self.device, dtype=torch.int64
            )
            diagonal = symmetric and rows == cols and positions is None
            width = 1
            oversized = None
            if self.modified:
                lens1, lens2 = lengths1[rows], lengths2[cols]
                largest = max(
                    lens1[lens1 <= _WORKSPACE_WIDTH].max(initial=1),
                    lens2[lens2 <= _WORKSPACE_WIDTH].max(initial=1),
                )
                width = 1 << (int(largest) - 1).bit_length()
                if lens1.max() > width or lens2.max() > width:
                    if positions is None:
                        oversized = np.flatnonzero((lens1[:, None] > width) | (lens2 > width))
                    else:
                        oversized = np.flatnonzero(
                            (lens1[positions // nc] > width) | (lens2[positions % nc] > width)
                        )
            result = torch.empty((2, count), dtype=getattr(torch, self.precision), device=self.device)
            threads = min(count, 64)
            _kernel(self.modified, width)[
                (count + threads - 1) // threads, threads, kernel_stream(a[0].device)
            ](
                *map(kernel_view, a),
                *map(kernel_view, b),
                self.tolerance,
                kernel_view(indices),
                diagonal,
                kernel_view(result),
            )
            if oversized is not None and oversized.size:
                pos = oversized if positions is None else positions[oversized]
                i, j = np.divmod(pos, nc)
                if diagonal:
                    upper = i <= j
                    oversized, i, j = oversized[upper], i[upper], j[upper]
                repaired = [self._recover(left, right, rows.start + x, cols.start + y) for x, y in zip(i, j)]
                values = torch.tensor(repaired, device=self.device, dtype=result.dtype).T
                result[:, oversized] = values
                if diagonal:
                    result[:, j * nc + i] = values
            yield rows, cols, positions, result


class CudaModifiedCosineLinear(CudaCosineLinear):
    """Exact direct and shifted path matching, with CPU workspace for rows over 2048 merged peaks."""

    modified = True

    def __init__(
        self,
        tolerance=0.01,
        mz_power=0.0,
        intensity_power=1.0,
        noise_cutoff=0.01,
        remove_precursor=True,
        offset_to_precursor=-1.6,
        *,
        batch_size=2048,
        precision="float64",
    ):
        super().__init__(
            tolerance,
            mz_power,
            intensity_power,
            noise_cutoff,
            remove_precursor,
            offset_to_precursor,
            batch_size=batch_size,
            precision=precision,
        )
