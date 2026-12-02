import numpy as np
import torch
from numba import cuda
from tqdm import tqdm

from ..peaks import PeakArrays
from ..utils import get_device
from ._base import CudaSimilarity
from .spectrum_similarity_functions import LOCAL_CANDIDATES, cosine_kernel, exact_score, peak_weights


def _positive_int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _scratch_size(n):
    # Bucket specializations so slightly different tile widths reuse compiled kernels.
    return 1 << (max(1, int(n)) - 1).bit_length()


class _GreedySimilarity(CudaSimilarity):
    """Shared greedy scoring parameters and CUDA batching.

    batch_size bounds each tile axis. n_max_peaks optionally lowers the device
    width below its 8192-peak safety cap. Pairs exceeding either peak cap or
    match_limit are scored from the complete preprocessed rows with matchms.
    precision selects FP64 (default) or FP32 device computation.
    """

    modified = False
    shift = 0.0

    def __init__(
        self,
        tolerance=0.01,
        mz_power=0.0,
        intensity_power=1.0,
        noise_cutoff=0.01,
        remove_precursor=True,
        offset_to_precursor=-1.6,
        batch_size=2048,
        n_max_peaks=None,
        match_limit=2048,
        precision="float64",
    ):
        self.tolerance = float(tolerance)
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        self.mz_power = float(mz_power)
        self.intensity_power = float(intensity_power)
        self.noise_cutoff = noise_cutoff
        self.remove_precursor = remove_precursor
        self.offset_to_precursor = offset_to_precursor
        self.batch_size = _positive_int("batch_size", batch_size)
        self.n_max_peaks = None if n_max_peaks is None else _positive_int("n_max_peaks", n_max_peaks)
        self.match_limit = _positive_int("match_limit", match_limit)
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        self.precision = precision

    @property
    def device(self):
        return get_device(require_cuda=True)

    def _inputs(self, spectra_1, spectra_2):
        def prepare(data, side):
            try:
                return PeakArrays.from_spectra(
                    data, self.modified, self.remove_precursor, self.offset_to_precursor, self.noise_cutoff
                )
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"{side}: {exc}") from exc

        left = prepare(spectra_1, "spectra_1")
        right = left if spectra_2 is None or spectra_2 is spectra_1 else prepare(spectra_2, "spectra_2")
        return left, right, spectra_2 is None and self.is_commutative

    def _batch(self, peaks, rows):
        lengths = peaks.lengths[rows]
        # Bound per-thread CUDA local memory. Larger spectra retain their full
        # host rows for exact recovery, including when a user supplies a cap.
        width = min(int(lengths.max(initial=0)), self.n_max_peaks or 8192, 8192)
        mz = np.ascontiguousarray(peaks.mz[rows, :width], dtype=self.precision)
        intensity = np.ascontiguousarray(peaks.intensities[rows, :width], dtype=self.precision)
        weights, norms = peak_weights(mz, intensity, lengths, self.mz_power, self.intensity_power)
        precursor = np.zeros(len(lengths)) if peaks.precursor_mz is None else peaks.precursor_mz[rows]
        return tuple(torch.tensor(a, device=self.device) for a in (mz, weights, norms, lengths, precursor))

    def _tile(self, rbatch, qbatch, positions, diagonal):
        rmz, qmz = rbatch[0], qbatch[0]
        count = len(rmz) * len(qmz) if positions is None else len(positions)
        indices = torch.tensor([] if positions is None else positions, dtype=torch.int64, device=rmz.device)
        result = torch.empty((2, count), dtype=rmz.dtype, device=rmz.device)
        retry = torch.zeros(count, dtype=torch.int32, device=rmz.device)
        width = _scratch_size(max(rmz.shape[1], qmz.shape[1]))
        limit = min(self.match_limit, rmz.shape[1] * qmz.shape[1] * (2 if self.modified else 1))
        if cuda.config.ENABLE_CUDASIM:

            def view(tensor):
                return tensor.numpy()

            stream = 0
        else:

            def view(tensor):
                return cuda.as_cuda_array(tensor, sync=False)

            stream = cuda.external_stream(torch.cuda.current_stream(rmz.device).cuda_stream)

        def launch(capacity, count_only=False):
            lanes = count
            heap_slots = 0
            if capacity > LOCAL_CANDIDATES:
                heap_slots = capacity
                bytes_per_heap = capacity * (3 * 4 + rmz.element_size())
                lanes = min(count, max(1, (64 << 20) // bytes_per_heap))
            heap_indices = torch.empty((lanes, 3, heap_slots), dtype=torch.int32, device=rmz.device)
            heap_values = torch.empty((lanes, heap_slots), dtype=rmz.dtype, device=rmz.device)
            kernel = cosine_kernel(width, capacity, self.precision, count_only)
            args = (
                *map(view, rbatch),
                *map(view, qbatch),
                view(indices),
                self.tolerance,
                self.shift,
                self.modified,
                limit,
                diagonal,
                view(result),
                view(retry),
                view(heap_indices),
                view(heap_values),
            )
            for start in range(0, count, lanes):
                size = min(lanes, count - start)
                threads = min(size, 64)
                kernel[(size + threads - 1) // threads, threads, stream](*args, start, size)

        capacity = limit
        if limit > LOCAL_CANDIDATES:
            launch(1, count_only=True)
            # Negative entries require the CPU oracle, positive entries give the
            # exact occupancy. A high configured limit alone costs no extra VRAM.
            capacity = max(0, int(retry.max().item()))
        launch(_scratch_size(capacity))
        return result, retry

    def _recover(self, left, right, i, j):
        def row(peaks, index):
            n = peaks.lengths[index]
            return np.column_stack((peaks.mz[index, :n], peaks.intensities[index, :n]))

        shifts = [self.shift]
        if self.modified:
            delta = left.precursor_mz[i] - right.precursor_mz[j]
            if abs(delta) > self.tolerance:
                shifts.append(delta)
        return exact_score(
            row(left, i), row(right, j), shifts, self.tolerance, self.mz_power, self.intensity_power
        )

    def _tiles(self, left, right, symmetric, requested, progress_bar):
        if not len(right):
            return
        batch = self.batch_size
        starts = range(0, len(left), batch) if requested is None else sorted(requested)
        for r in tqdm(starts, desc="Scoring reference batches", disable=not progress_bar):
            rows = slice(r, min(r + batch, len(left)))
            rbatch = self._batch(left, rows)
            columns = (
                range(r if symmetric else 0, len(right), batch) if requested is None else sorted(requested[r])
            )
            for c in columns:
                cols = slice(c, min(c + batch, len(right)))
                qbatch = rbatch if right is left and r == c else self._batch(right, cols)
                positions = None if requested is None else np.asarray(requested[r][c], dtype=np.intp)
                diagonal = symmetric and r == c and positions is None
                result, retry = self._tile(rbatch, qbatch, positions, diagonal)
                failed = torch.nonzero(retry).flatten().cpu().numpy()
                if failed.size:
                    width = cols.stop - c
                    local = failed if positions is None else positions[failed]
                    rr, cc = np.divmod(local, width)
                    repaired = [self._recover(left, right, r + i, c + j) for i, j in zip(rr, cc)]
                    # Preserve exact oracle values for host outputs and sparse
                    # predicates even when the device fast path used float32.
                    result = result.to(torch.float64)
                    values = torch.tensor(repaired, dtype=torch.float64, device=result.device).T
                    result[:, failed] = values
                    if diagonal:
                        result[:, cc * width + rr] = values
                yield rows, cols, positions, result


class CudaCosineGreedy(_GreedySimilarity):
    """matchms greedy cosine on CUDA, with an optional fixed shift of query m/z."""

    def __init__(
        self,
        tolerance=0.01,
        mz_power=0.0,
        intensity_power=1.0,
        noise_cutoff=0.01,
        remove_precursor=True,
        offset_to_precursor=-1.6,
        batch_size=2048,
        n_max_peaks=None,
        match_limit=2048,
        precision="float64",
        shift=0.0,
    ):
        super().__init__(
            tolerance,
            mz_power,
            intensity_power,
            noise_cutoff,
            remove_precursor,
            offset_to_precursor,
            batch_size,
            n_max_peaks,
            match_limit,
            precision,
        )
        self.shift = float(shift)

    @property
    def is_commutative(self):
        return self.shift == 0
