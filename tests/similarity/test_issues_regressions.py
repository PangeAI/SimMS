import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.similarity import CosineGreedy, ModifiedCosineGreedy
from numba import cuda
from scipy.sparse import coo_array

from simms import PeakArrays
from simms.similarity import CudaCosineGreedy, CudaModifiedCosine, CudaModifiedCosineGreedy


pytestmark = pytest.mark.github_ci


def spectrum(mz, intensities, precursor=600.0):
    return Spectrum(
        np.asarray(mz, dtype=float),
        np.asarray(intensities, dtype=float),
        {"precursor_mz": precursor},
        metadata_harmonization=False,
    )


def test_issue6_original_lewisgeng_spectrum():
    mz, intensities = np.loadtxt(Path(__file__).parent / "fixtures" / "issue6_lewisgeng.txt", unpack=True)
    assert len(mz) == 577 and np.sum(intensities**2) == 28007149
    s = spectrum(mz, intensities)
    args = dict(tolerance=0.1, remove_precursor=False, noise_cutoff=0.0)
    expected = CosineGreedy(**args).pair(s, s)
    sim = CudaCosineGreedy(**args)
    actual = sim.pair(s, s)
    assert actual["score"] == expected["score"] == 1.0
    assert actual["matches"] == expected["matches"] == 577
    sparse = sim.sparse_matrix([s], score_filter=lambda v: v["score"] == 1)
    assert sparse.to_coo("matches").data.tolist() == [577]


@pytest.mark.parametrize(
    "method,oracle", [(CudaCosineGreedy, CosineGreedy), (CudaModifiedCosineGreedy, ModifiedCosineGreedy)]
)
def test_exactly_full_and_truncated_recovery(method, oracle, monkeypatch):
    s = spectrum([100, 101], [1, 1000])
    sim = method(match_limit=2, noise_cutoff=0)
    recover = sim._recover
    calls = []

    def counted(*args):
        calls.append(args[-2:])
        return recover(*args)

    monkeypatch.setattr(sim, "_recover", counted)
    expected = oracle(noise_cutoff=0).pair(s, s)
    assert sim.pair(s, s)["matches"] == 2
    assert calls == []
    for limit, cap in [(1, None), (2, 1)]:
        sim.match_limit, sim.n_max_peaks = limit, cap
        got = sim.matrix([s], [s], array_type="torch")
        assert got[:, 0, 0].tolist() == [expected["score"], expected["matches"]]
    assert calls == [(0, 0), (0, 0)]


class PublicSpectrum:
    def __init__(self):
        self.reads = 0

    @property
    def peaks(self):
        self.reads += 1
        assert self.reads == 1
        return SimpleNamespace(mz=np.array([100.0, 150.0]), intensities=np.array([1.0, 2.0]))

    def get(self, key, default=None):
        return 500.0 if key == "precursor_mz" else default


def test_issue9_public_peaks_read_once_for_object_array_including_retry():
    s = PublicSpectrum()
    rows = np.array([s], dtype=object)
    result = calculate_scores(rows, rows, CudaCosineGreedy(match_limit=1))
    assert s.reads == 1 and isinstance(result, Scores)
    assert result.to_array("matches").item() == 2


@pytest.mark.parametrize(
    "bad,reason",
    [
        (np.array([[100.0, 1.0]]), "object ndarray"),
        (np.array([1.0]), "object ndarray"),
        ([None], r"spectra\[0\]"),
        ([object()], r"spectra\[0\]"),
        ([np.array([1.0, 2.0])], r"spectra\[0\]"),
    ],
)
def test_issue9_invalid_input_identifies_side_and_element(bad, reason):
    with pytest.raises(TypeError, match="spectra_2: .*" + reason):
        CudaCosineGreedy().matrix([], bad)


@pytest.mark.parametrize("method", [CudaCosineGreedy, CudaModifiedCosine])
def test_issue9_empty_axes_empty_rows_and_zero_norm(method):
    empty = spectrum([], [])
    zero = spectrum([1, 2], [0, 0])
    sim = method()
    for rows, cols, shape in [([], None, (0, 0)), ([empty], [], (1, 0)), ([], [empty], (0, 1))]:
        assert sim.matrix(rows, cols).shape == sim.sparse_matrix(rows, cols).shape == shape
    for s in (empty, zero):
        assert sim.pair(s, s).item() == (0.0, 0)


@pytest.mark.parametrize(
    "method,oracle", [(CudaCosineGreedy, CosineGreedy), (CudaModifiedCosineGreedy, ModifiedCosineGreedy)]
)
def test_collection_direct_csr_and_calculate_scores(method, oracle, monkeypatch):
    rows = [spectrum([100.01, 100.02, 150], [1, 2, 5]), spectrum([100.04, 151], [3, 4], 601.0)]
    coll = SpectraCollection(rows, mz_precision=0.1)
    expected = oracle().matrix(list(coll), list(coll), progress_bar=False)

    def forbid(*args):
        pytest.fail("Scoring reconstructed a Spectrum from a collection row")

    monkeypatch.setattr(SpectraCollection, "_spectrum_from_row", forbid)
    got = calculate_scores(coll, coll, method(batch_size=1))
    for field in expected.score_fields:
        np.testing.assert_allclose(got.to_array(field), expected.to_array(field), rtol=1e-14)


def test_sparse_projection_explicit_coordinates_mirroring_and_zero_hits():
    peaks = PeakArrays.from_peak_lists([[100, 200], [100, 150], [80]], [[1, 1], [1, 1], [1]])
    sim = CudaCosineGreedy(remove_precursor=False, batch_size=1)
    selected = sim.sparse_matrix(
        peaks,
        idx_row=[0, 0, 1, 2],
        idx_col=[0, 1, 0, 2],
        score_fields=["matches"],
        score_filter=lambda s: s["score"] < 0.9,
    )
    assert selected.score_fields == ("matches",)
    coo = selected.to_coo("matches")
    assert isinstance(coo, coo_array)
    assert sorted(zip(coo.row, coo.col, coo.data)) == [(0, 1, 1), (1, 0, 1)]
    for result in [
        sim.sparse_matrix(peaks, score_filter=lambda _: False),
        sim.sparse_matrix(peaks, idx_row=[], idx_col=[]),
        sim.sparse_matrix(peaks, peaks, [0], [2]),
    ]:
        for field in sim.score_fields:
            stored = result.to_coo(field)
            assert stored.dtype == sim.score_datatype[field]
            assert stored.nnz == 0 and stored.shape == (3, 3)


def test_sparse_default_filter_applies_to_full_score_before_projection():
    # One valid zero-product match, with nonzero norm on both sides.
    a, b = spectrum([10, 20], [0, 1]), spectrum([10, 30], [1, 1])
    sim = CudaCosineGreedy(noise_cutoff=0)
    assert sim.pair(a, b).item() == (0.0, 1)
    assert sim.sparse_matrix([a], [b], score_fields=["matches"]).to_coo().nnz == 0
    kept = sim.sparse_matrix([a], [b], score_fields=["matches"], score_filter=lambda s: s["matches"] > 0)
    assert kept.to_coo().data.tolist() == [1]


@pytest.mark.parametrize("delta,expected_count", [(0.0, 0), (0.08, 0), (0.15, 1)])
def test_modified_near_zero_precursor_shift(delta, expected_count):
    a, b = spectrum([100], [1]), spectrum([100.15], [1], 600.0 + delta)
    args = dict(tolerance=0.1)
    expected = ModifiedCosineGreedy(**args).pair(a, b)
    assert CudaModifiedCosine is CudaModifiedCosineGreedy
    actual = CudaModifiedCosine(**args).pair(a, b)
    assert actual.item() == expected.item()
    assert actual["matches"] == expected_count


@pytest.mark.parametrize("mz_power,intensity_power", [(0.0, 0.0), (-1.0, -0.5)])
def test_norm_uses_only_active_slots(mz_power, intensity_power):
    rows = [spectrum([100], [1]), spectrum([100, 150, 200], [1, 2, 3])]
    args = dict(mz_power=mz_power, intensity_power=intensity_power)
    expected = CosineGreedy(**args).matrix(rows, progress_bar=False)
    actual = CudaCosineGreedy(**args).matrix(rows)
    for f in actual.score_fields:
        np.testing.assert_allclose(actual.to_array(f), expected.to_array(f), rtol=1e-14)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_output_projection_and_device(precision):
    peaks = PeakArrays.from_peak_lists([[50], [50, 70], [80]], [[1], [2, 3], [2]])
    sim = CudaCosineGreedy(remove_precursor=False, precision=precision, batch_size=2)
    fields = ("matches", "score")
    tensor = sim.matrix(peaks, score_fields=fields, array_type="torch")
    host = sim.matrix(peaks, score_fields=fields, array_type="numpy")
    assert tensor.shape == (2, 3, 3) and tensor.dtype == getattr(torch, precision)
    assert tensor.is_cuda == (not cuda.config.ENABLE_CUDASIM)
    assert host.dtype.names == fields
    for i, field in enumerate(fields):
        np.testing.assert_array_equal(tensor[i].cpu().numpy(), host[field])
    assert sim.matrix(peaks, score_fields=["score"]).score_fields == ("score",)


@pytest.mark.parametrize("method", [CudaCosineGreedy, CudaModifiedCosineGreedy])
def test_constructor_serialization_and_validation(method):
    sim = method(precision="float32", n_max_peaks=17)
    serialized = sim.to_dict()
    assert serialized.pop("__Similarity__") == method.__name__
    assert set(serialized) == set(inspect.signature(method).parameters)
    assert method(**serialized).to_dict() == sim.to_dict()
    for bad in [dict(batch_size=0), dict(n_max_peaks=-1), dict(match_limit=1.5), dict(precision="int32")]:
        with pytest.raises(ValueError):
            method(**bad)
    for fields in [[], ["missing"], ["score", "score"]]:
        with pytest.raises(ValueError):
            sim.matrix([], score_fields=fields)


@pytest.mark.parametrize("array_type", ["scores", "numpy"])
def test_host_output_tiles_and_reference_reuse(array_type, monkeypatch):
    refs = PeakArrays.from_peak_lists([[100.0]] * 5, [[1.0]] * 5)
    queries = PeakArrays.from_peak_lists([[100.0]] * 7, [[1.0]] * 7)
    sim = CudaCosineGreedy(remove_precursor=False, batch_size=3)
    transfers, allocations = [], []
    batch, empty = sim._batch, torch.empty

    def record_batch(peaks, rows):
        transfers.append((len(peaks), rows.start))
        return batch(peaks, rows)

    def record_allocation(shape, **kwargs):
        allocations.append(shape)
        return empty(shape, **kwargs)

    monkeypatch.setattr(sim, "_batch", record_batch)
    monkeypatch.setattr(torch, "empty", record_allocation)
    actual = sim.matrix(refs, queries, array_type=array_type)
    assert actual.shape == (5, 7)
    assert [start for peaks, start in transfers if peaks == len(refs)] == [0, 3]
    assert [shape for shape in allocations if len(shape) == 2 and shape[0] == 2 and shape[1]] == [
        (2, 9),
        (2, 9),
        (2, 3),
        (2, 6),
        (2, 6),
        (2, 2),
    ]
    assert all(np.prod(shape) < 35 for shape in allocations)


def test_pair_launch_and_explicit_sparse_work(monkeypatch):
    s = spectrum([1], [1])
    sim = CudaCosineGreedy()
    tile = sim._tile
    launches = []

    def record(left, right, positions, diagonal):
        launches.append((len(left[0]), len(right[0]), None if positions is None else positions.tolist()))
        return tile(left, right, positions, diagonal)

    monkeypatch.setattr(sim, "_tile", record)
    assert sim.pair(s, s).item() == (1.0, 1)
    sim.sparse_matrix([s] * 4, [s] * 5, [0, 2], [3, 1])
    assert launches == [(1, 1, None), (4, 5, [3, 11])]


def test_large_candidate_limit_honored_at_exact_capacity(monkeypatch):
    # 46 identical masses on each side produce exactly 2116 ordered candidates.
    # This also exercises global scratch when a single heap outgrows local memory.
    s = spectrum([100] * 46, np.arange(1, 47))
    sim = CudaCosineGreedy(match_limit=46**2)
    monkeypatch.setattr(sim, "_recover", lambda *args: pytest.fail("spurious overflow"))
    actual = sim.pair(s, s)
    assert actual.item() == CosineGreedy().pair(s, s).item()


@pytest.mark.parametrize(
    "args",
    [
        {"idx_row": [0]},
        {"idx_col": [0]},
        {"idx_row": [0], "idx_col": [0, 1]},
        {"idx_row": [0], "idx_col": [-1]},
        {"idx_row": [2], "idx_col": [0]},
        {"idx_row": [0.5], "idx_col": [0]},
    ],
)
def test_invalid_sparse_coordinates(args):
    peaks = PeakArrays.from_peak_lists([[10]], [[1]], [20])
    with pytest.raises((ValueError, TypeError)):
        CudaCosineGreedy().sparse_matrix(peaks, **args)


@pytest.mark.parametrize(
    "gpu,cpu", [(CudaCosineGreedy, CosineGreedy), (CudaModifiedCosineGreedy, ModifiedCosineGreedy)]
)
def test_rectangular_fp64_scores_against_matchms(gpu, cpu):
    rng = np.random.default_rng(117)

    def spectra(n):
        result = []
        for _ in range(n):
            size = rng.integers(8, 32)
            mz = np.sort(rng.integers(1, 50, size))
            result.append(spectrum(mz, rng.uniform(0.05, 1.0, size), float(rng.integers(45, 50))))
        return result

    refs, queries = spectra(5), spectra(7)
    args = dict(mz_power=0.5, intensity_power=0.75, noise_cutoff=0.1)
    expected = cpu(**args).matrix(refs, queries, progress_bar=False)
    actual = gpu(**args, batch_size=3).matrix(refs, queries, progress_bar=False)
    for field in actual.score_fields:
        np.testing.assert_array_equal(actual.to_array(field), expected.to_array(field))


def test_fp32_truncation_keeps_oracle_precision_before_sparse_filter():
    a, b = spectrum([100, 200], [1, 2]), spectrum([100, 211], [1, 3])
    expected = CosineGreedy().pair(a, b)
    assert float(np.float32(expected["score"])) != float(expected["score"])
    sim = CudaCosineGreedy(n_max_peaks=1, precision="float32")
    assert sim.pair(a, b).item() == expected.item()
    sparse = sim.sparse_matrix([a], [b], score_filter=lambda s: s["score"] == expected["score"])
    assert sparse.to_coo("score").data.tolist() == [expected["score"]]
