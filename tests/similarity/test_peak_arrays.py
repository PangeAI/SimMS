import numpy as np
import pytest

from simms import PeakArrays


pytestmark = pytest.mark.github_ci


@pytest.mark.parametrize(
    "mz,ints,lengths,error",
    [
        ([1.0], [1.0], [1], ValueError),
        ([[1.0]], [[1.0, 2.0]], [1], ValueError),
        ([[1]], [[1.0]], [1], TypeError),
        ([[1.0]], [[1]], [1], TypeError),
        ([[1.0]], [[1.0]], [[1]], ValueError),
        ([[1.0]], [[1.0]], [0.5], ValueError),
        ([[1.0]], [[1.0]], [-1], ValueError),
        ([[1.0]], [[1.0]], [2], ValueError),
        ([[np.nan]], [[1.0]], [1], ValueError),
        ([[1.0]], [[np.inf]], [1], ValueError),
        ([[2.0, 1.0]], [[1.0, 1.0]], [2], ValueError),
    ],
)
def test_invalid_arrays(mz, ints, lengths, error):
    with pytest.raises(error):
        PeakArrays(np.array(mz), np.array(ints), np.array(lengths))


@pytest.mark.parametrize("precursor", [[], [0], [-1], [np.nan], [np.inf], [[5]]])
def test_invalid_precursor(precursor):
    with pytest.raises(ValueError, match="precursor_mz"):
        PeakArrays.from_peak_lists([[1]], [[1]], precursor)


@pytest.mark.parametrize(
    "mz,ints", [([[1, 2, 3]], [[7]]), ([1], [[3]]), ([[[1, 2]]], [[3, 4]]), ([[1]], [[2], [3]])]
)
def test_peak_lists_reject_misaligned_rows(mz, ints):
    with pytest.raises(ValueError):
        PeakArrays.from_peak_lists(mz, ints)


def test_padding_slicing_and_dtype():
    mz = np.array([[1.0, 1.0, np.nan], [3.0, 99.0, 101.0]])
    peaks = PeakArrays(mz, mz, np.array([2, 1]), np.array([500.0, 501.0]))
    assert peaks.mz.tolist() == peaks.intensities.tolist() == [[1.0, 1.0, 0.0], [3.0, 0.0, 0.0]]
    assert np.isnan(mz[0, 2])
    assert peaks[1:].precursor_mz.tolist() == [501.0]
    stacked, lengths = peaks.to_width(1)
    assert stacked.shape == (2, 2, 1)
    assert lengths.tolist() == [1, 1]
    small = PeakArrays.from_spectra(peaks, dtype=np.float32)
    assert small.mz.dtype == small.intensities.dtype == np.float32
    assert small.precursor_mz.dtype == np.float64


def test_crop_then_relative_noise_inclusive_boundaries():
    # The strongest peak is cropped. Both the exact m/z and noise cutoffs survive.
    p = PeakArrays.from_peak_lists([[3, 4, 8.4, 9, 10], [11]], [[0.49, 0.5, 1, 90, 100], [1]], [10, 10])
    got = PeakArrays.from_spectra(p, remove_precursor=True, noise_cutoff=0.5)
    assert got.lengths.tolist() == [2, 0]
    assert got.mz.tolist() == [[4, 8.4], [0, 0]]
    assert got.intensities.tolist() == [[0.5, 1], [0, 0]]
    assert p.lengths.tolist() == [5, 1]


def test_optional_precursor_missing_from_part_of_a_collection():
    from matchms import SpectraCollection, Spectrum

    rows = [
        Spectrum(np.array([100.0]), np.array([1.0]), m, metadata_harmonization=False)
        for m in [{}, {"precursor_mz": 200.0}]
    ]
    coll = SpectraCollection(rows)
    assert PeakArrays.from_spectra(coll).precursor_mz is None
    with pytest.raises(ValueError, match=r"spectra\[0\].*precursor_mz"):
        PeakArrays.from_spectra(coll, require_precursor=True)


def test_preprocessing_preserves_matchms_float32_boundary():
    from matchms import Spectrum
    from matchms.similarity.spectrum_similarity_functions import _process_spectrum_peaks

    mz = np.array([100, 100.25], dtype=np.float32)
    s = Spectrum(mz, np.ones_like(mz), {"precursor_mz": 100.25 - 1e-7}, metadata_harmonization=False)
    args = dict(remove_precursor=True, offset_to_precursor=0.0, noise_cutoff=0.01)
    expected = _process_spectrum_peaks(s, **args)
    got = PeakArrays.from_spectra([s], **args)
    np.testing.assert_array_equal(got.mz[0], expected[:, 0])
