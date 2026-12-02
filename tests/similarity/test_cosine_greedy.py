import numpy as np
import pytest
from simms.similarity import CudaCosineGreedy
from ..builder_Spectrum import SpectrumBuilder


def compute_expected_score(mz_power, intensity_power, spectrum_1, spectrum_2, matches):
    intensity1 = spectrum_1.peaks.intensities
    mz1 = spectrum_1.peaks.mz
    intensity2 = spectrum_2.peaks.intensities
    mz2 = spectrum_2.peaks.mz
    multiply_matching_intensities = (
        (mz1[matches[0]] ** mz_power)
        * (intensity1[matches[0]] ** intensity_power)
        * (mz2[matches[1]] ** mz_power)
        * (intensity2[matches[1]] ** intensity_power)
    )
    denominator = np.sqrt((((mz1**mz_power) * (intensity1**intensity_power)) ** 2).sum()) * np.sqrt(
        (((mz2**mz_power) * (intensity2**intensity_power)) ** 2).sum()
    )
    expected_score = multiply_matching_intensities.sum() / denominator
    return expected_score


@pytest.mark.parametrize(
    "peaks, tolerance, mz_power, intensity_power, expected_matches",
    [
        [
            [
                [
                    np.array([100, 200, 300, 500, 510], dtype="float"),
                    np.array([0.1, 0.2, 1.0, 0.3, 0.4], dtype="float"),
                ],
                [
                    np.array([100, 200, 290, 490, 510], dtype="float"),
                    np.array([0.1, 0.2, 1.0, 0.3, 0.4], dtype="float"),
                ],
            ],
            0.1,
            0.0,
            1.0,
            [[0, 1, 4], [0, 1, 4]],
        ],
        [
            [
                [
                    np.array([100, 299, 300, 301, 510], dtype="float"),
                    np.array([0.1, 1.0, 0.2, 0.3, 0.4], dtype="float"),
                ],
                [
                    np.array([100, 300, 301, 511], dtype="float"),
                    np.array([0.1, 1.0, 0.3, 0.4], dtype="float"),
                ],
            ],
            0.2,
            0.0,
            1.0,
            [[0, 2, 3], [0, 1, 2]],
        ],
        [
            [
                [
                    np.array([100, 299, 300, 301, 510], dtype="float"),
                    np.array([0.1, 1.0, 0.2, 0.3, 0.4], dtype="float"),
                ],
                [
                    np.array([100, 300, 301, 511], dtype="float"),
                    np.array([0.1, 1.0, 0.3, 0.4], dtype="float"),
                ],
            ],
            2.0,
            0.0,
            1.0,
            [[0, 1, 3, 4], [0, 1, 2, 3]],
        ],
        [
            [
                [
                    np.array([100, 200, 300, 500, 510], dtype="float"),
                    np.array([0.1, 0.2, 1.0, 0.3, 0.4], dtype="float"),
                ],
                [
                    np.array([100, 200, 290, 490, 510], dtype="float"),
                    np.array([0.1, 0.2, 1.0, 0.3, 0.4], dtype="float"),
                ],
            ],
            1.0,
            0.5,
            2.0,
            [[0, 1, 4], [0, 1, 4]],
        ],
    ],
)
@pytest.mark.github_ci
def test_cosine_greedy_pair(peaks, tolerance, mz_power, intensity_power, expected_matches):
    builder = SpectrumBuilder()
    spectrum_1 = builder.with_mz(peaks[0][0]).with_intensities(peaks[0][1]).build()
    spectrum_2 = builder.with_mz(peaks[1][0]).with_intensities(peaks[1][1]).build()

    cosine_greedy = CudaCosineGreedy(
        remove_precursor=False,
        noise_cutoff=0.0,
        batch_size=8,
        tolerance=tolerance,
        mz_power=mz_power,
        intensity_power=intensity_power,
    )
    score = cosine_greedy.pair(spectrum_1, spectrum_2)

    expected_score = compute_expected_score(
        mz_power, intensity_power, spectrum_1, spectrum_2, expected_matches
    )

    assert score["score"] == pytest.approx(expected_score, 0.0001), (
        f"Expected different cosine score. {score['score']:.5f} {expected_score:.5f}"
    )
    assert score["matches"] == len(expected_matches[0]), "Expected different number of matching peaks."


@pytest.mark.parametrize("self_comparison", [True, False])
@pytest.mark.github_ci
def test_cosine_greedy_matrix(self_comparison):
    from matchms.similarity import CosineGreedy

    builder = SpectrumBuilder().with_metadata({"precursor_mz": 400.0})
    spectra = [
        builder.with_mz(mz).with_intensities(weights).build()
        for mz, weights in [([100, 200], [1, 2]), ([100, 250], [2, 1]), ([150], [1])]
    ]
    queries = None if self_comparison else spectra[1:]
    expected = CosineGreedy().matrix(spectra, queries, progress_bar=False)
    actual = CudaCosineGreedy(batch_size=2).matrix(spectra, queries, progress_bar=False)
    assert actual.score_fields == ("score", "matches")
    for field in actual.score_fields:
        np.testing.assert_allclose(actual.to_array(field), expected.to_array(field), rtol=1e-14)


@pytest.mark.github_ci
@pytest.mark.parametrize("match_limit", [1, 8])
def test_fixed_shift_is_directional_even_in_self_matrix(match_limit):
    from simms import PeakArrays

    peaks = PeakArrays.from_peak_lists([[100, 105], [95, 100]], [[1, 2], [1, 2]])
    sim = CudaCosineGreedy(shift=5, match_limit=match_limit, remove_precursor=False)
    scores = sim.matrix(peaks)
    assert scores.to_array("matches").tolist() == [[1, 2], [0, 1]]
    assert scores.to_array("score")[0, 1] == pytest.approx(1)


@pytest.mark.github_ci
def test_tied_products_use_reversed_stable_order():
    from matchms.similarity import CosineGreedy

    # At equal product the later reference takes the shared query peak.
    builder = SpectrumBuilder()
    r = builder.with_mz([10, 12]).with_intensities([1, 1]).build()
    q = builder.with_mz([9, 11]).with_intensities([0.5, 1]).build()
    args = dict(tolerance=1, remove_precursor=False)
    expected = CosineGreedy(**args).pair(r, q)
    actual = CudaCosineGreedy(**args).pair(r, q)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape == ()
    np.testing.assert_allclose(actual["score"], expected["score"], rtol=1e-14)
    assert actual["matches"] == expected["matches"]


@pytest.mark.github_ci
def test_default_fp64_tolerance_boundary_and_explicit_fp32():
    from matchms.similarity import CosineGreedy

    builder = SpectrumBuilder().with_metadata({"precursor_mz": 1500}).with_intensities([1])
    r, q = builder.with_mz([1000.0]).build(), builder.with_mz([1000.00999999]).build()
    assert CudaCosineGreedy().pair(r, q).item() == CosineGreedy().pair(r, q).item() == (1.0, 1)
    assert CudaCosineGreedy(precision="float32").pair(r, q).item() == (0.0, 0)
