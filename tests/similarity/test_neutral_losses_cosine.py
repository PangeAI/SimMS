from inspect import signature
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.importing import load_from_mgf
from matchms.similarity import NeutralLossesCosine

from simms import PeakArrays
from simms.similarity.CudaNeutralLossesCosine import CudaNeutralLossesCosine
from simms.utils import get_device


def spectrum(mz, intensity, precursor=None):
    metadata = {} if precursor is None else {"precursor_mz": precursor}
    return Spectrum(np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float), metadata,
                    metadata_harmonization=False)


def check_scores(actual, expected):
    np.testing.assert_array_equal(actual.to_array("matches"), expected.to_array("matches"))
    np.testing.assert_allclose(actual.to_array("score"), expected.to_array("score"), rtol=2e-14, atol=0)


@pytest.mark.github_ci
def test_defaults_and_serialization():
    cpu, gpu = signature(NeutralLossesCosine).parameters, signature(CudaNeutralLossesCosine).parameters
    assert list(gpu) == [*cpu, "batch_size", "n_max_peaks", "match_limit", "precision"]
    assert all(gpu[k].default == v.default for k, v in cpu.items())
    config = CudaNeutralLossesCosine(precision="float32", n_max_peaks=7, batch_size=3).to_dict()
    assert config.pop("__Similarity__") == "CudaNeutralLossesCosine"
    assert config == {**{k: v.default for k, v in gpu.items()},
                      "precision": "float32", "n_max_peaks": 7, "batch_size": 3}


@pytest.mark.github_ci
@pytest.mark.parametrize("precursor", [None, "invalid", 0.0, -1, np.inf, np.nan])
def test_precursor_required_even_without_crop(precursor):
    with pytest.raises(ValueError, match=r"spectra_2.*precursor_mz"):
        CudaNeutralLossesCosine(remove_precursor=False).pair(
            spectrum([40], [1], 100), spectrum([40], [1], precursor)
        )


@pytest.mark.github_ci
@pytest.mark.parametrize("delta,second_mz,count", [(0, 50, 1), (10, 50, 0), (10, 60, 1), (0.125, 50.25, 1)])
def test_only_shifted_candidates_including_small_shifts(delta, second_mz, count):
    a, b = spectrum([50], [1], 120), spectrum([second_mz], [3], str(120 + delta))
    args = dict(tolerance=0.125)
    assert CudaNeutralLossesCosine(**args).pair(a, b).item() == NeutralLossesCosine(**args).pair(a, b).item()
    assert CudaNeutralLossesCosine(**args).pair(a, b)["matches"] == count


@pytest.mark.github_ci
@pytest.mark.parametrize("caps", [{}, {"match_limit": 1}, {"n_max_peaks": 1}])
def test_crop_noise_original_masses_and_recovery_before_sparse_filter(caps):
    # Crop the strongest peak first. The peaks on both inclusive thresholds survive.
    a = spectrum([10, 20, 30, 98.4, 99], [0.49, 0.5, 0.6, 1, 100], 100)
    b = spectrum([30, 40, 50, 118.4, 119], [0.49, 0.8, 1, 0.5, 100], 120)
    args = dict(noise_cutoff=0.5, mz_power=1.5, intensity_power=0.75)
    cpu, gpu = NeutralLossesCosine(**args), CudaNeutralLossesCosine(**args, **caps)
    expected = cpu.pair(a, b)
    got = gpu.pair(a, b)
    assert got.dtype == expected.dtype and got.shape == ()
    assert got["matches"] == expected["matches"] == 3
    np.testing.assert_allclose(got["score"], expected["score"], rtol=2e-14)
    sparse = gpu.sparse_matrix([a, b], idx_row=[0], idx_col=[1], score_fields=["score"],
                               score_filter=lambda s: s["matches"] == 3)
    assert sparse.score_fields == ("score",)
    np.testing.assert_allclose(sparse.to_array(), [[0, expected["score"]], [expected["score"], 0]], rtol=2e-14)


@pytest.mark.github_ci
def test_adapters_dense_torch_sparse_and_zero_hits():
    rows = [spectrum([40, 80], [1, 2], 100), spectrum([50, 70], [2, 1], 110),
            spectrum([12], [1], 125)]
    cpu, gpu = NeutralLossesCosine(), CudaNeutralLossesCosine(batch_size=2)
    for data in (rows, PeakArrays.from_spectra(rows), SpectraCollection(rows)):
        oracle_rows = list(data) if isinstance(data, SpectraCollection) else rows
        expected = cpu.matrix(oracle_rows, progress_bar=False)
        got = calculate_scores(data, None, gpu)
        assert isinstance(got, Scores)
        check_scores(got, expected)
        check_scores(gpu.sparse_matrix(data, progress_bar=False), expected)
        tensor = gpu.matrix(data, array_type="torch", score_fields=["matches", "score"])
        assert tensor.device.type == get_device() and tensor.dtype == torch.float64
        np.testing.assert_array_equal(tensor[0].cpu(), expected.to_array("matches"))
        np.testing.assert_allclose(tensor[1].cpu(), expected.to_array("score"), rtol=2e-14)
    opts = dict(idx_row=[1, 0, 2], idx_col=[0, 1, 2], progress_bar=False)
    check_scores(gpu.sparse_matrix(rows, **opts), cpu.sparse_matrix(rows, **opts))
    opts = dict(idx_row=[0], idx_col=[0], progress_bar=False)
    zero = gpu.sparse_matrix(rows[:1], rows[-1:], **opts)
    assert zero.shape == (1, 1) and zero.to_coo("score").nnz == zero.to_coo("matches").nnz == 0


@pytest.mark.github_ci
def test_zero_norm_matches_and_no_matches():
    a = spectrum([40], [0], 100)
    b = spectrum([80], [1], 100)
    for sim in [NeutralLossesCosine(), CudaNeutralLossesCosine()]:
        assert sim.pair(a, b).item() == (0.0, 0)
        with pytest.raises(ZeroDivisionError):
            sim.pair(a, a)


@pytest.mark.github_ci
def test_pesticide_reference_matrix():
    path = Path(__file__).parents[1] / "data" / "pesticides.mgf"
    rows = list(islice(load_from_mgf(str(path)), 8))
    args = dict(mz_power=0.5, intensity_power=0.75)
    expected = NeutralLossesCosine(**args).matrix(rows[:5], rows[2:], progress_bar=False)
    actual = CudaNeutralLossesCosine(**args, batch_size=3).matrix(rows[:5], rows[2:], progress_bar=False)
    check_scores(actual, expected)
