"""Array-native input for spectral similarity scoring."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from matchms import SpectraCollection
from matchms.similarity.spectrum_similarity_functions import filter_noise, filter_peaks_above_precursor


def _check_row(mz, intensities, index):
    if mz.ndim != 1 or intensities.shape != mz.shape:
        raise ValueError(f"row {index}: mz and intensities must be aligned 1D arrays")
    if not (np.isfinite(mz).all() and np.isfinite(intensities).all()):
        raise ValueError(f"row {index}: active peaks must be finite")
    if np.any(mz[1:] < mz[:-1]):
        raise ValueError(f"row {index}: mz must be sorted in non-decreasing order")


def _spectrum_rows(spectra):
    if isinstance(spectra, PeakArrays):
        for i, n in enumerate(spectra.lengths):
            precursor = None if spectra.precursor_mz is None else spectra.precursor_mz[i]
            yield spectra.mz[i, :n], spectra.intensities[i, :n], precursor
    elif isinstance(spectra, SpectraCollection):
        fragments = spectra.fragments
        csr = fragments.array
        mz = fragments.bin_to_mz(csr.indices)
        precursors = spectra.metadata.get("precursor_mz")
        for i in range(len(spectra)):
            row = slice(csr.indptr[i], csr.indptr[i + 1])
            yield mz[row], csr.data[row], None if precursors is None else precursors.iloc[i]
    else:
        if isinstance(spectra, np.ndarray):
            if spectra.ndim != 1 or spectra.dtype != object:
                raise TypeError(
                    "spectra must be a 1D object ndarray of spectra; use PeakArrays for numeric data"
                )
        elif not isinstance(spectra, Iterable) or isinstance(spectra, (str, bytes, Mapping)):
            raise TypeError("expected an iterable of spectra, SpectraCollection or PeakArrays")
        for i, spectrum in enumerate(spectra):
            try:
                peaks = spectrum.peaks
                mz, intensities = peaks.mz, peaks.intensities
            except AttributeError as exc:
                raise TypeError(
                    f"spectra[{i}]: expected a spectrum with public peaks, got {type(spectrum).__name__}"
                ) from exc
            get = getattr(spectrum, "get", None)
            yield mz, intensities, get("precursor_mz", None) if get else None


@dataclass(frozen=True, eq=False)
class PeakArrays:
    """Sorted, zero-padded peak rows. Only the first lengths[i] entries are active."""

    mz: np.ndarray
    intensities: np.ndarray
    lengths: np.ndarray
    precursor_mz: np.ndarray | None = None

    def __post_init__(self):
        mz, intensities = np.asarray(self.mz), np.asarray(self.intensities)
        lengths = np.asarray(self.lengths)
        if mz.ndim != 2 or intensities.shape != mz.shape:
            raise ValueError("mz and intensities must be 2D arrays with identical shape")
        if mz.dtype.kind != "f" or intensities.dtype.kind != "f":
            raise TypeError("mz and intensities must be floating-point arrays")
        if lengths.shape != (len(mz),) or lengths.dtype.kind not in "iu":
            raise ValueError("lengths must be a 1D integral array with one entry per spectrum")
        if np.any(lengths < 0) or np.any(lengths > mz.shape[1]):
            raise ValueError("lengths must be between zero and the array width")
        # Own the buffers so fixing dirty padding never mutates the caller's arrays.
        mz, intensities, lengths = mz.copy(), intensities.copy(), lengths.astype(np.intp, copy=True)
        for i, n in enumerate(lengths):
            _check_row(mz[i, :n], intensities[i, :n], i)
            mz[i, n:] = 0
            intensities[i, n:] = 0
        arrays = dict(mz=mz, intensities=intensities, lengths=lengths)
        if self.precursor_mz is not None:
            precursor = np.array(self.precursor_mz, dtype=np.float64, copy=True)
            if precursor.shape != lengths.shape or not np.all(np.isfinite(precursor) & (precursor > 0)):
                raise ValueError("precursor_mz must contain one positive finite value per spectrum")
            arrays["precursor_mz"] = precursor
        for name, array in arrays.items():
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def __len__(self):
        return len(self.lengths)

    @property
    def width(self):
        return self.mz.shape[1]

    def __getitem__(self, index):
        if not isinstance(index, slice):
            raise TypeError("PeakArrays supports slicing by spectrum rows")
        precursor = None if self.precursor_mz is None else self.precursor_mz[index]
        return PeakArrays(self.mz[index], self.intensities[index], self.lengths[index], precursor)

    def to_width(self, width, dtype=np.float32):
        """Return stacked peak planes and lengths capped at the requested width."""
        if not isinstance(width, (int, np.integer)) or width < 0:
            raise ValueError("width must be a non-negative integer")
        result = np.zeros((2, len(self), width), dtype=dtype)
        n = min(width, self.width)
        result[0, :, :n], result[1, :, :n] = self.mz[:, :n], self.intensities[:, :n]
        return result, np.minimum(self.lengths, width).astype(np.intp)

    @classmethod
    def from_peak_lists(cls, mz_lists, intensity_lists, precursor_mz=None, dtype=np.float64):
        """Pad aligned, one-dimensional arrays without truncating any peaks."""
        if len(mz_lists) != len(intensity_lists):
            raise ValueError("mz_lists and intensity_lists must contain the same number of spectra")
        rows = []
        for i, (mz, intensities) in enumerate(zip(mz_lists, intensity_lists)):
            mz, intensities = np.asarray(mz, dtype=dtype), np.asarray(intensities, dtype=dtype)
            if mz.ndim != 1 or mz.shape != intensities.shape:
                raise ValueError(f"row {i}: mz and intensities must be aligned 1D arrays")
            rows.append((mz, intensities))
        lengths = np.array([len(m) for m, _ in rows], dtype=np.intp)
        mz = np.zeros((len(rows), lengths.max(initial=0)), dtype=dtype)
        intensities = np.zeros_like(mz)
        for i, (m, x) in enumerate(rows):
            mz[i, : len(m)] = m
            intensities[i, : len(m)] = x
        return cls(mz, intensities, lengths, precursor_mz)

    @classmethod
    def from_spectra(
        cls,
        spectra,
        require_precursor=False,
        remove_precursor=False,
        offset_to_precursor=-1.6,
        noise_cutoff=0.0,
        dtype=np.float64,
    ):
        """Extract public peaks once, crop at the precursor, then filter relative noise."""
        denoise = noise_cutoff is not None and noise_cutoff > 0
        if isinstance(spectra, cls) and not remove_precursor and not denoise:
            if require_precursor and len(spectra) and spectra.precursor_mz is None:
                raise ValueError("spectra[0]: missing precursor_mz")
            if spectra.mz.dtype == spectra.intensities.dtype == dtype:
                return spectra

        masses, signals, precursors = [], [], []
        for i, (mz, intensity, precursor) in enumerate(_spectrum_rows(spectra)):
            # matchms stacks the two peak columns before filtering. Preserve that
            # dtype here, including float32 rounding at the precursor boundary.
            mz, intensity = np.asarray(mz), np.asarray(intensity)
            common_dtype = np.result_type(mz, intensity)
            if common_dtype.kind not in "fiu":
                raise TypeError(f"spectra[{i}]: expected numeric mz and intensities")
            mz, intensity = mz.astype(common_dtype, copy=False), intensity.astype(common_dtype, copy=False)
            _check_row(mz, intensity, i)
            if precursor is not None:
                try:
                    precursor = float(precursor)
                except (TypeError, ValueError):
                    precursor = None
                if precursor is not None and (not np.isfinite(precursor) or precursor <= 0):
                    precursor = None
            if precursor is None and (require_precursor or remove_precursor):
                raise ValueError(f"spectra[{i}]: expected positive finite precursor_mz")
            if remove_precursor:
                mz, intensity = filter_peaks_above_precursor(mz, intensity, precursor, offset_to_precursor)
            if denoise:
                mz, intensity = filter_noise(mz, intensity, noise_cutoff)
            masses.append(mz)
            signals.append(intensity)
            precursors.append(precursor)
        return cls.from_peak_lists(masses, signals, None if None in precursors else precursors, dtype)
