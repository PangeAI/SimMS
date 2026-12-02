from inspect import signature
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.importing import load_from_mgf
from matchms.similarity import EntropyGreedy
from matchms.similarity.base_similarity import BaseSimilarityWithSparse

from simms import PeakArrays
from simms.similarity.CudaEntropyGreedy import CudaEntropyGreedy
from simms.utils import get_device


def spectrum(mz, intensity, precursor=None):
    metadata = {} if precursor is None else {"precursor_mz": precursor}
    return Spectrum(np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float), metadata,
                    metadata_harmonization=False)


def assert_scores(actual, expected):
    if np.asarray(actual).dtype == np.float32 or np.asarray(expected).dtype == np.float32:
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-16)


@pytest.mark.github_ci
def test_constructor_and_serialization():
    gpu = CudaEntropyGreedy("hybrid", dtype=np.float32, weighted=False, batch_size=3)
    assert isinstance(gpu, BaseSimilarityWithSparse)
    assert gpu.score_fields == ("score",) and gpu.score_datatype == np.dtype("float32")
    cpu_params = signature(EntropyGreedy).parameters
    gpu_params = signature(CudaEntropyGreedy).parameters
    assert list(gpu_params)[:len(cpu_params)] == list(cpu_params)
    assert all(gpu_params[k].default == v.default for k, v in cpu_params.items())
    config = gpu.to_dict()
    assert config.pop("__Similarity__") == "CudaEntropyGreedy"
    assert config == {**{k: v.default for k, v in cpu_params.items()}, "matching_mode": "hybrid",
                      "dtype": "float32", "weighted": False, "batch_size": 3}
    assert CudaEntropyGreedy(**config).to_dict() == gpu.to_dict()


@pytest.mark.github_ci
@pytest.mark.parametrize("mode", ["fragment", "neutral_loss", "hybrid"])
@pytest.mark.parametrize("use_ppm", [True, False])
def test_order_cleaning_merge_and_missing_precursors(mode, use_ppm):
    # Direct and shifted candidates compete for the same physical peaks. The
    # high-intensity precursor is cropped before noise filtering and merging.
    rows = [spectrum([10, 10.003, 20, 30, 40, 99], [2, 0.5, 8, 3, 5, 1000], 100),
            spectrum([20, 30, 30.004, 50, 109], [9, 4, 1, 1, 1000], 110),
            spectrum([20, 30, 50], [3, 1, 7]), spectrum([], [], 120)]
    args = dict(matching_mode=mode, use_ppm=use_ppm, tolerance=100 if use_ppm else 0.01,
                noise_cutoff=0.05, merge_within=0.005)
    gpu, cpu = CudaEntropyGreedy(**args, batch_size=2), EntropyGreedy(**args)
    for data in (rows, SpectraCollection(rows)):
        expected = cpu.matrix(list(data), progress_bar=False).to_array()
        actual = gpu.matrix(data, progress_bar=False).to_array()
        assert_scores(actual, expected)
        if mode == "neutral_loss":
            assert not actual[2].any()
        assert not actual[3].any()
    assert_scores(gpu.pair(rows[0], rows[1]), cpu.pair(rows[0], rows[1]))


@pytest.mark.github_ci
@pytest.mark.parametrize("mode", ["fragment", "neutral_loss"])
@pytest.mark.parametrize("use_ppm", [False, True])
def test_inclusive_symmetric_tolerance(mode, use_ppm):
    a, b = (spectrum([99], [1], 200), spectrum([101], [1], 200))
    boundary = 20000.0 if use_ppm else 2.0
    for tolerance, expected in [(boundary, 1.0), (np.nextafter(boundary, 0.0), 0.0)]:
        args = dict(matching_mode=mode, use_ppm=use_ppm, tolerance=tolerance)
        assert CudaEntropyGreedy(**args).pair(a, b) == EntropyGreedy(**args).pair(a, b) == expected


@pytest.mark.github_ci
def test_ppm_uses_signed_loss_mass_and_da_accepts_negative_losses():
    s = spectrum([101], [1], 100)
    for use_ppm in (True, False):
        args = dict(matching_mode="neutral_loss", tolerance=0.5, use_ppm=use_ppm, remove_precursor=False)
        assert CudaEntropyGreedy(**args).pair(s, s) == EntropyGreedy(**args).pair(s, s) == float(not use_ppm)


@pytest.mark.github_ci
@pytest.mark.parametrize("mode, pairs", [
    ("fragment", [(1, 0), (2, 1)]),
    ("neutral_loss", [(3, 2), (1, 1), (0, 0)]),
    ("hybrid", [(1, 0), (2, 1), (3, 2)]),
])
def test_unweighted_from_jensen_shannon_terms(mode, pairs):
    a, b = spectrum([10, 20, 30, 40], [1, 2, 3, 4], 100), spectrum([20, 30, 50], [1, 1, 3], 110)
    p, q = np.array([1, 2, 3, 4]) / 20, np.array([1, 1, 3]) / 10
    expected = sum(p[i] * np.log2((p[i] + q[j]) / p[i]) + q[j] * np.log2((p[i] + q[j]) / q[j])
                   for i, j in pairs)
    assert_scores(CudaEntropyGreedy(mode, weighted=False).pair(a, b), expected)
    weighted = EntropyGreedy(mode).pair(a, b)
    assert not np.isclose(expected, weighted)
    assert_scores(CudaEntropyGreedy(mode).pair(a, b), weighted)


@pytest.mark.github_ci
def test_reverse_loss_walk_prefers_higher_fragment_mz():
    a, b = spectrum([40, 40.25], [9, 1], 100), spectrum([50], [1], 110)
    args = dict(matching_mode="neutral_loss", tolerance=0.25)
    assert_scores(CudaEntropyGreedy(**args).pair(a, b), EntropyGreedy(**args).pair(a, b))


@pytest.mark.github_ci
def test_high_entropy_leaves_weights_unchanged():
    a = spectrum(np.arange(48), np.tile([1, 2, 3], 16))
    b = spectrum(np.arange(24), np.tile([3, 2, 1], 8))
    expected = EntropyGreedy().pair(a, b)
    for weighted in (True, False):
        assert_scores(CudaEntropyGreedy(weighted=weighted).pair(a, b), expected)


@pytest.mark.github_ci
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_native_inputs_score_containers_and_restricted_sparse(dtype):
    rows = [spectrum([20, 40], [0.3, 1], 100), spectrum([20, 50], [1, 3], 110),
            spectrum([8], [1], 120)]
    gpu, cpu = CudaEntropyGreedy("hybrid", dtype=dtype, batch_size=2), EntropyGreedy("hybrid", dtype=dtype)
    for data in (PeakArrays.from_spectra(rows), SpectraCollection(rows)):
        oracle_rows = list(data) if isinstance(data, SpectraCollection) else rows
        expected = cpu.matrix(oracle_rows, progress_bar=False).to_array()
        got = calculate_scores(data, None, gpu)
        assert isinstance(got, Scores) and got.score_fields == ("score",)
        assert_scores(got.to_array(), expected)
        tensor = gpu.matrix(data, score_fields=("score",), array_type="torch", progress_bar=False)
        assert tensor.device.type == get_device() and tensor.dtype == getattr(torch, np.dtype(dtype).name)
        assert_scores(tensor.cpu().numpy(), expected)
        got = gpu.sparse_matrix(data, progress_bar=False)
        assert got.is_sparse and got.to_coo().dtype == dtype
        assert_scores(got.to_array(), expected)
        for coords in [([0, 1, 0], [1, 0, 0]), ([1], [0]), ([], [])]:
            opts = dict(idx_row=coords[0], idx_col=coords[1], score_filter=lambda x: x > 0.2, progress_bar=False)
            assert_scores(gpu.sparse_matrix(data, **opts).to_array(), cpu.sparse_matrix(oracle_rows, **opts).to_array())
        zero = gpu.sparse_matrix(data[:1], data[-1:], idx_row=[0], idx_col=[0])
        assert zero.shape == (1, 1) and zero.to_coo().nnz == 0
    pair = gpu.pair(rows[0], rows[1])
    assert pair.shape == () and pair.dtype == dtype
    assert gpu.matrix([], rows, array_type="numpy").shape == (0, 3)
    assert gpu.sparse_matrix(rows, []).shape == (3, 0)


@pytest.mark.github_ci
def test_missing_precursor_in_peak_arrays():
    data = PeakArrays.from_peak_lists([[10], [10]], [[1], [1]])
    assert not CudaEntropyGreedy("neutral_loss").matrix(data).to_array().any()
    np.testing.assert_array_equal(CudaEntropyGreedy("hybrid").matrix(data).to_array(), np.ones((2, 2)))


@pytest.mark.github_ci
def test_hybrid_over_cap_recovered_before_sparse_filter_and_mirror():
    # The only eligible match lies beyond the 8192nd peak, on the loss pass.
    a = spectrum(np.arange(1, 8194), np.ones(8193), 10000)
    b = spectrum([18193], [1], 20000)
    gpu, cpu = CudaEntropyGreedy("hybrid"), EntropyGreedy("hybrid")
    expected = cpu.pair(a, b).item()
    assert expected > 0
    assert_scores(gpu.pair(a, b), expected)
    opts = dict(idx_row=[0], idx_col=[1], score_filter=lambda v: v >= expected)
    assert_scores(gpu.sparse_matrix([a, b], **opts).to_array(), [[0, expected], [expected, 0]])


@pytest.mark.parametrize("length", [8192, 8193])
def test_hybrid_cap_boundary_and_bitset_word_edges(length):
    a = spectrum(np.arange(length), np.ones(length), 10000)
    b = spectrum([31, 32, 63, 64, 191, length + 8], [1, 2, 3, 4, 5, 6], 10010)
    rows = [a, b]
    expected = EntropyGreedy("hybrid").matrix(rows, progress_bar=False)
    actual = CudaEntropyGreedy("hybrid").matrix(rows, progress_bar=False)
    assert_scores(actual.to_array(), expected.to_array())


@pytest.mark.github_ci
@pytest.mark.parametrize("mode", ["fragment", "neutral_loss", "hybrid"])
def test_pesticide_reference_matrix(mode):
    path = Path(__file__).parents[1] / "data" / "pesticides.mgf"
    rows = list(islice(load_from_mgf(str(path)), 8))
    args = dict(matching_mode=mode, merge_within=0.01, use_ppm=True, tolerance=30.0)
    expected = EntropyGreedy(**args).matrix(rows[:5], rows[2:], progress_bar=False)
    actual = CudaEntropyGreedy(**args, batch_size=3).matrix(rows[:5], rows[2:], array_type="numpy")
    assert_scores(actual, expected.to_array())
