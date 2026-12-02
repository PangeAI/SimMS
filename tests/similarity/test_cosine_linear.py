import importlib
import inspect

import numpy as np
import pytest
import torch
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.similarity import CosineLinear, ModifiedCosineLinear

from simms import PeakArrays
from simms.similarity.CudaCosineLinear import CudaCosineLinear, CudaModifiedCosineLinear
from simms.utils import get_device


IMPLEMENTATIONS = [(CosineLinear, CudaCosineLinear), (ModifiedCosineLinear, CudaModifiedCosineLinear)]


def spectrum(mz, intensity, precursor=None):
    return Spectrum(
        np.asarray(mz, float),
        np.asarray(intensity, float),
        metadata={} if precursor is None else {"precursor_mz": precursor},
        metadata_harmonization=False,
    )


def inputs():
    return [
        spectrum([10, 10.25, 10.5, 11, 12, 28.5], [1, 1, 0.1, 0.6, 0, 0.8], 30.0),
        spectrum([11, 12, 13, 20], [0.6, 1, 0.8, 0.001], 31.0),
        spectrum([], [], 30.0),
        spectrum([10, 12], [0, 0], 30.0),
        spectrum([10.125, 12, 13], [0.2, 1, 0.4], 30.25),
    ]


@pytest.mark.github_ci
@pytest.mark.parametrize("cpu,gpu", IMPLEMENTATIONS)
def test_defaults_and_preprocessing_once(cpu, gpu, monkeypatch):
    params = inspect.signature(cpu).parameters
    scorer = gpu(batch_size=2)
    assert {p: getattr(scorer, p) for p in params} == {p: s.default for p, s in params.items()}
    assert scorer.to_dict() == {"__Similarity__": gpu.__name__, **vars(scorer)}
    module = importlib.import_module("simms.similarity.CudaCosineLinear")
    original = module.sirius_merge_close_peaks
    calls = []

    def counted(peaks, tolerance):
        calls.append(len(peaks))
        return original(peaks, tolerance)

    monkeypatch.setattr(module, "sirius_merge_close_peaks", counted)
    data = inputs()
    actual = calculate_scores(data, data, scorer)
    expected = cpu().matrix(data, data, progress_bar=False)
    assert isinstance(actual, Scores)
    assert len(calls) == len(data)
    np.testing.assert_allclose(actual.to_array("score"), expected.to_array("score"), atol=1e-14)
    np.testing.assert_array_equal(actual.to_array("matches"), expected.to_array("matches"))


@pytest.mark.github_ci
@pytest.mark.parametrize("cpu,gpu", IMPLEMENTATIONS)
@pytest.mark.parametrize("container", ["collection", "peaks"])
def test_containers_sparse_and_torch(cpu, gpu, container):
    data = inputs()
    source = SpectraCollection(data) if container == "collection" else PeakArrays.from_spectra(data)
    oracle = source if container == "collection" else data
    kwargs = dict(tolerance=0.125, mz_power=0.5, intensity_power=0.5, noise_cutoff=None)
    scorer = gpu(batch_size=2, **kwargs)
    expected = cpu(**kwargs).matrix(oracle, progress_bar=False)
    score = expected.to_array("score")
    actual = scorer.matrix(source, score_fields=("matches", "score"), array_type="torch", progress_bar=False)
    assert actual.device.type == get_device()
    assert actual.dtype == torch.float64
    np.testing.assert_allclose(actual[1].cpu(), score, rtol=1e-13)
    np.testing.assert_array_equal(actual[0].cpu(), expected.to_array("matches"))
    sparse = scorer.sparse_matrix(
        source,
        idx_row=[0, 0, 1],
        idx_col=[0, 1, 4],
        score_fields=["matches"],
        score_filter=lambda x: x["score"] > 0.5,
    )
    assert sparse.is_sparse
    retained = np.zeros(score.shape, int)
    for i, j in [(0, 0), (0, 1), (1, 4)]:
        if score[i, j] > 0.5:
            retained[i, j] = retained[j, i] = expected.to_array("matches")[i, j]
    np.testing.assert_array_equal(sparse.to_array(), retained)


@pytest.mark.github_ci
@pytest.mark.parametrize("cpu,gpu", IMPLEMENTATIONS)
def test_merge_window_ties_and_precursors(cpu, gpu):
    a = spectrum([10, 10.25, 10.5], [1, 1, 0.5], 40.0)
    b = spectrum([10, 30], [2, 0.5], 40.0)
    kwargs = dict(tolerance=0.125, remove_precursor=False)
    actual = gpu(**kwargs).pair(a, b)
    assert actual.shape == ()
    assert actual["score"] == pytest.approx(4 / 4.25)
    np.testing.assert_allclose(actual["score"], cpu(**kwargs).pair(a, b)["score"])
    assert actual["matches"] == 1
    missing = spectrum([1], [1])
    with pytest.raises(AssertionError, match="Precursor_mz"):
        gpu(remove_precursor=True).pair(missing, a)
    if gpu is CudaModifiedCosineLinear:
        with pytest.raises(AssertionError, match="Precursor_mz"):
            gpu(remove_precursor=False).pair(missing, a)
    else:
        assert gpu().pair(missing, missing)["matches"] == 1


@pytest.mark.github_ci
def test_modified_path_ties_zero_edges_and_duplicate_partner():
    # The middle edge has the same benefit as both outer edges together.
    # The CPU backtracking rule selects the last edge on a tie.
    for x, y, shift in [([1, 2], [2, 1], 1.0), ([0, 1], [1, 0], 1.0), ([1, 1], [1, 1], 0.1875)]:
        a = spectrum([10, 11], x, 30.0)
        mz = [10.09375, 11.09375] if shift < 1 else [11, 12]
        b = spectrum(mz, y, 30.0 + shift)
        kwargs = dict(tolerance=0.125, noise_cutoff=None)
        actual = CudaModifiedCosineLinear(**kwargs).pair(a, b)
        expected = ModifiedCosineLinear(**kwargs).pair(a, b)
        assert actual["score"] == pytest.approx(expected["score"], abs=1e-14)
        assert actual["matches"] == expected["matches"]


@pytest.mark.github_ci
def test_direct_counts_zero_product_modified_excludes_it():
    a = spectrum([1, 2], [1, 0], 10.0)
    b = spectrum([1, 2], [1, 1], 10.0)
    assert CudaCosineLinear(noise_cutoff=None).pair(a, b)["matches"] == 2
    assert CudaModifiedCosineLinear(noise_cutoff=None).pair(a, b)["matches"] == 1


@pytest.mark.parametrize("cpu,gpu", IMPLEMENTATIONS)
def test_workspace_boundary_and_long_rows(cpu, gpu):
    def row(n):
        return spectrum(np.arange(n, dtype=float), np.linspace(0.5, 1.0, n), n + 10.0)

    data = [row(2048), row(2049), row(9)]
    scorer = gpu(batch_size=2)
    expected = cpu().matrix(data, progress_bar=False)
    actual = scorer.matrix(data, array_type="numpy")
    np.testing.assert_array_equal(actual["matches"], expected.to_array("matches"))
    np.testing.assert_allclose(actual["score"], expected.to_array("score"), atol=2e-14)
    sparse = scorer.sparse_matrix(data, idx_row=[1], idx_col=[2])
    assert sparse.to_array("matches")[1, 2] == expected.to_array("matches")[1, 2]


@pytest.mark.github_ci
def test_shifted_random_paths():
    rng = np.random.default_rng(630)
    data = []
    for i in range(12):
        mz = np.sort(rng.choice(18, size=12, replace=False)).astype(float) + 10
        data.append(spectrum(mz, rng.integers(0, 5, len(mz)), 45.0 + i % 5))
    scorer = CudaModifiedCosineLinear(batch_size=4, noise_cutoff=None)
    actual = scorer.matrix(data[:7], data[5:], array_type="numpy")
    expected = ModifiedCosineLinear(noise_cutoff=None).matrix(data[:7], data[5:], progress_bar=False)
    np.testing.assert_allclose(actual["score"], expected.to_array("score"), atol=2e-14)
    np.testing.assert_array_equal(actual["matches"], expected.to_array("matches"))


@pytest.mark.github_ci
@pytest.mark.parametrize("cpu,gpu", IMPLEMENTATIONS)
def test_fp64_product_rounding_and_accumulation_order(cpu, gpu):
    rng = np.random.default_rng(731)
    data = [
        spectrum(np.sort(rng.choice(50, size=30, replace=False)), rng.random(30), 60.0 + i) for i in range(5)
    ]
    actual = gpu(batch_size=3).matrix(data, array_type="numpy")
    expected = cpu().matrix(data, progress_bar=False)
    np.testing.assert_array_equal(actual["matches"], expected.to_array("matches"))
    np.testing.assert_array_equal(actual["score"], expected.to_array("score"))
