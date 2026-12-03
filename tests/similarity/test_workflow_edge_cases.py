"""Release workflows using the public matchms 1.0.0 interfaces."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from matchms import Pipeline, Scores, SpectraCollection, Spectrum, calculate_scores
from matchms import similarity as cpu
from matchms.importing import load_from_mgf
from matchms.pipeline import create_workflow
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.sparse import coo_array

from simms import PeakArrays
from simms import similarity as gpu
from simms.utils import download, get_device, process_spectrum
from tests.utils import assert_scores_equal


METHODS = (
    gpu.CudaCosineGreedy, gpu.CudaModifiedCosineGreedy, gpu.CudaNeutralLossesCosine,
    gpu.CudaEntropyGreedy, gpu.CudaCosineLinear, gpu.CudaModifiedCosineLinear,
    gpu.CudaBinnedEmbeddingSimilarity, gpu.CudaFingerprintSimilarity,
)
COSINES = tuple(cls for cls in METHODS if "Cosine" in cls.__name__)
GREEDY = COSINES[:3]
CHEMICALS = (
    ("CCO", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"),
    ("CCCC", "IJDNQMDRQITEOD-UHFFFAOYSA-N"),
    ("CCCO", "BDERNNFJNOPAEC-UHFFFAOYSA-N"),
)


def parameters(cls):
    if cls is gpu.CudaFingerprintSimilarity:
        pytest.importorskip("chemap")
        return {"fingerprint_generator": GetMorganGenerator(radius=2, fpSize=64)}
    return {}


def spectrum(mz, precursor=200.5, dtype=float, compound=0):
    mz = np.asarray(mz, dtype=dtype)
    smiles, key = CHEMICALS[compound]
    metadata = {"smiles": smiles, "inchikey": key}
    if precursor is not None:
        metadata["precursor_mz"] = precursor
    return Spectrum(mz, np.arange(1, mz.size + 1, dtype=dtype), metadata, metadata_harmonization=False)


@pytest.fixture
def mgf(tmp_path):
    path = tmp_path / "library.mgf"
    path.write_text("".join(
        f"BEGIN IONS\nTITLE=row{i}\nPEPMASS={mass}\nSMILES={smiles}\nINCHIKEY={key}\n"
        f"50 1\n{60 + i} 2\nEND IONS\n"
        for i, ((smiles, key), mass) in enumerate(zip(CHEMICALS, [200, 200.05, 400]))
    ))
    return path


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
def test_mgf_iterators_persistence_and_masked_pipeline(cls, mgf, tmp_path):
    kwargs = parameters(cls)
    sim = cls(batch_size=2, **kwargs)
    oracle = getattr(cpu, cls.__name__[4:])(**kwargs)
    rows = list(load_from_mgf(mgf))
    expected = oracle.matrix(rows, progress_bar=False)
    atol = 2e-7 if cls is gpu.CudaFingerprintSimilarity else 1e-12
    assert expected.shape == (3, 3)
    config = json.loads(json.dumps(sim.to_dict()))
    assert config.pop("__Similarity__") == cls.__name__
    restored = cls(**config)

    dense = calculate_scores(load_from_mgf(mgf), load_from_mgf(mgf), sim)
    same_iterator = load_from_mgf(mgf)
    for output in (dense, sim.matrix(same_iterator, same_iterator), restored.matrix(load_from_mgf(mgf)),
                   sim.matrix(load_from_mgf(mgf), load_from_mgf(mgf))):
        assert_scores_equal(output, expected, atol=atol)
    sparse = sim.sparse_matrix(load_from_mgf(mgf))
    for result in (dense, sparse):
        path = tmp_path / "scores.npz"
        result.save(path)
        saved = Scores.load(path)
        assert_scores_equal(saved, result, atol=0)
        for field in expected.score_fields:
            assert saved.to_array(field).dtype == expected.to_array(field).dtype
            np.testing.assert_allclose(saved.to_array(field), expected.to_array(field), atol=atol, rtol=0)

    workflow = create_workflow(score_computations=[
        ["PrecursorMzMatch", {"tolerance": 0.1}], ["mask", {"operation": "==", "value": True}],
        [cls, config],
    ])
    pipeline = Pipeline(workflow, progress_bar=False)
    pipeline.run(str(mgf), create_report=False)
    mask = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    assert pipeline.scores.is_sparse
    for field in expected.score_fields:
        np.testing.assert_allclose(pipeline.scores.to_array(field), expected.to_array(field) * mask,
                                   atol=atol, rtol=0)


@pytest.mark.github_ci
def test_mgf_peak_arrays(mgf):
    peaks = PeakArrays.from_spectra(load_from_mgf(mgf))
    np.testing.assert_array_equal(peaks.lengths, [2, 2, 2])
    np.testing.assert_array_equal(peaks.mz[:, 1], [60, 61, 62])
    assert gpu.CudaModifiedCosine is gpu.CudaModifiedCosineGreedy


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
def test_sparse_coordinates_filters_and_projection(cls):
    rows = [spectrum([50, 60 + i], compound=i) for i in range(3)]
    sim = cls(batch_size=2, **parameters(cls))
    dense = sim.matrix(rows)
    for self_comparison in (True, False):
        rhs = None if self_comparison else rows
        coords = [(2, 0), (1, 0), (2, 0), (1, 1)]
        i, j = zip(*coords)
        fields = sim.score_fields
        for selected in ([["matches", "score"], ["score"], ["matches"]] if len(fields) == 2 else [["score"]]):
            def keep(value):
                return value["matches"] == 1 if len(fields) == 2 else value < 0.999

            scores = sim.sparse_matrix(rows, rhs, idx_row=i, idx_col=j,
                                       score_filter=keep, score_fields=selected)
            assert scores.score_fields == tuple(selected)
            for field in selected:
                expected = np.zeros(dense.shape)
                for r, c in coords:
                    if r != c:
                        expected[r, c] = dense.to_array(field)[r, c]
                        if self_comparison:
                            expected[c, r] = expected[r, c]
                np.testing.assert_allclose(scores.to_array(field), expected)
                assert scores.to_coo(field).nnz == np.count_nonzero(expected)
    empty = sim.sparse_matrix(rows, idx_row=[], idx_col=[])
    assert empty.shape == (3, 3)
    for field in empty.score_fields:
        assert empty.to_coo(field).nnz == 0
    if len(sim.score_fields) == 1:
        with pytest.raises(ValueError, match="score field"):
            sim.sparse_matrix(rows, score_fields=["matches"])


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("symmetric", [True, False], ids=["self", "rectangular"])
@pytest.mark.parametrize("explicit", [False, True], ids=["all_pairs", "coordinates"])
def test_sparse_thresholds_match_callable(cls, symmetric, explicit):
    rows = [spectrum([50, 60 + i], compound=i) for i in range(3)]
    rhs = None if symmetric else rows[1:]
    sim = cls(batch_size=2, **parameters(cls))
    options = {"score_fields": sim.score_fields[::-1], "progress_bar": False}
    if explicit:
        options.update(idx_row=[2, 1, 1, 0, 0], idx_col=[0, 0, 1, 1, 1])
    thresholds = {"min_score": 0.125}
    if sim.is_structured_score:
        thresholds["min_matches"] = 2

    def keep(s):
        return s["score"] >= 0.125 and s["matches"] >= 2 if sim.is_structured_score else s >= 0.125

    actual = sim.sparse_matrix(rows, rhs, **thresholds, **options)
    expected = sim.sparse_matrix(rows, rhs, score_filter=keep, **options)
    empty = sim.sparse_matrix(rows, rhs, min_score=2, **options)
    assert actual.shape == expected.shape == empty.shape == (3, 3 if symmetric else 2)
    assert actual.score_fields == expected.score_fields == sim.score_fields[::-1]
    for field in actual.score_fields:
        a, b, e = (result.to_coo(field) for result in (actual, expected, empty))
        assert isinstance(a, coo_array) and isinstance(e, coo_array)
        assert a.dtype == b.dtype == e.dtype
        assert e.nnz == 0
        assert a.nnz == len(set(zip(a.row, a.col)))
        for attr in ("row", "col", "data"):
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", [gpu.CudaCosineLinear, gpu.CudaEntropyGreedy, gpu.CudaBinnedEmbeddingSimilarity])
def test_sparse_device_compaction_boundaries_and_custom_predicates(cls, monkeypatch):
    # Inject the same recovered tile to cover NaN, exact ties, explicit zero
    # fields and a float64 threshold between adjacent float32 scores.
    sim = cls(dtype=np.float32) if cls is gpu.CudaEntropyGreedy else cls(precision="float32")
    structured = sim.is_structured_score
    data = [[float("nan"), 0, 0.5, 0.75], [2, 2, 0, 2]]
    tile = torch.tensor(data if structured else data[0], dtype=torch.float32, device=get_device())
    monkeypatch.setattr(sim, "_inputs", lambda *args: (range(1), range(4), False))
    monkeypatch.setattr(sim, "_tiles", lambda *args: [(slice(0, 1), slice(0, 4), None, tile)])
    transfers = []
    cpu = torch.Tensor.cpu

    def track_cpu(tensor, *args, **kwargs):
        transfers.append(tensor.shape[-1])
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", track_cpu)
    def scores(**kwargs):
        return sim.sparse_matrix([], progress_bar=False, **kwargs)

    default = scores().to_coo("score")
    assert default.col.tolist() == ([0, 3] if structured else [0, 2, 3])
    assert np.isnan(default.data[0])
    assert max(transfers) == default.nnz
    transfers.clear()
    called = []

    def keep(s):
        value = s["score"] if structured else s
        called.append(float(value))
        return value == 0.75

    result = scores(min_score=0.5, score_filter=keep, score_fields=["matches"] if structured else ["score"])
    assert called == [0.5, 0.75]
    assert max(transfers) == 2
    assert result.to_coo(result.score_fields[0]).col.tolist() == [3]
    higher = np.nextafter(np.float64(0.5), np.inf)
    assert scores(min_score=higher).to_coo("score").col.tolist() == [3]
    assert scores(min_score=np.nan).to_coo("score").nnz == 0
    if structured:
        assert scores(min_matches=2).to_coo("matches").col.tolist() == [0, 1, 3]
        assert scores(min_score=0, min_matches=2).to_coo("matches").col.tolist() == [1, 3]
    monkeypatch.setattr(sim, "keep_score", keep)
    called.clear()
    assert scores().to_coo("score").col.tolist() == [3]
    assert len(called) == 4 and np.isnan(called[0])
    called.clear()
    assert scores(min_score=0.75).to_coo("score").col.tolist() == [3]
    assert called == [0.75]


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
def test_precursor_values_and_collection_missing_values(cls):
    kwargs = parameters(cls)
    sim, oracle = cls(**kwargs), getattr(cpu, cls.__name__[4:])(**kwargs)
    reference = [spectrum([50])]
    for precursor in ("200.5", None, np.nan, np.inf, 0., -1.):
        query = [spectrum([50], precursor)]
        if (precursor is None or precursor != precursor or precursor in (0., -1.)) and (
            cls in GREEDY or cls is gpu.CudaModifiedCosineLinear
        ):
            with pytest.raises(AssertionError, match="(?i)precursor"):
                oracle.matrix(reference, query)
            with pytest.raises((AssertionError, ValueError), match="(?i)precursor"):
                sim.matrix(reference, query)
        elif precursor == np.inf and cls in GREEDY:
            # Raw peak buffers deliberately require a finite precursor for cropping/shifting.
            assert np.isfinite(oracle.matrix(reference, query).to_array("score")).all()
            with pytest.raises(ValueError, match="finite precursor_mz"):
                sim.matrix(reference, query)
        else:
            assert_scores_equal(sim.matrix(reference, query), oracle.matrix(reference, query), atol=2e-7)

    coll = SpectraCollection([spectrum([50], None), spectrum([50], np.nan, compound=1),
                              spectrum([50], 200.5, compound=2)])
    if cls in GREEDY or cls is gpu.CudaModifiedCosineLinear:
        with pytest.raises((ValueError, AssertionError), match="(?i)precursor"):
            sim.matrix(coll)
        with pytest.raises(AssertionError, match="(?i)precursor"):
            oracle.matrix(list(coll))
    else:
        assert_scores_equal(sim.matrix(coll), oracle.matrix(list(coll)), atol=2e-7)


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
def test_empty_axes_and_peak_rows(cls):
    rows = [spectrum([]), spectrum([40], compound=1), spectrum([40, 40, 80], compound=2)]
    kwargs = parameters(cls)
    sim, oracle = cls(**kwargs), getattr(cpu, cls.__name__[4:])(**kwargs)
    for source in ([], iter(()), PeakArrays.from_peak_lists([], []), SpectraCollection(rows)[:0]):
        assert sim.matrix(source).shape == sim.sparse_matrix(source).shape == (0, 0)
        assert sim.matrix(source, rows).shape == (0, 3)
        assert sim.sparse_matrix(rows, source).shape == (3, 0)
    assert_scores_equal(sim.matrix(rows), oracle.matrix(rows), atol=2e-7)


@pytest.mark.github_ci
def test_empty_spectra_collection_constructor():
    with pytest.raises(ValueError, match="at least one Spectrum"):
        SpectraCollection([])


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", [*COSINES, gpu.CudaEntropyGreedy])
@pytest.mark.parametrize("kwargs", [{"remove_precursor": True}, {"remove_precursor": False, "noise_cutoff": 2}])
def test_all_peaks_filtered(cls, kwargs):
    rows = [spectrum([60], 50), spectrum([70, 80], 50)]
    assert_scores_equal(cls(**kwargs).matrix(rows), getattr(cpu, cls.__name__[4:])(**kwargs).matrix(rows))


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", COSINES)
def test_zero_powers_ignore_padding(cls):
    rows = [spectrum([40, 40, 80]), spectrum([40]), spectrum([])]
    kwargs = dict(mz_power=0, intensity_power=0)
    assert_scores_equal(cls(**kwargs).matrix(rows), getattr(cpu, cls.__name__[4:])(**kwargs).matrix(rows))


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS[:-1])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
def test_numeric_peak_dtypes(cls, dtype):
    # matchms Spectrum requires floating peaks. Its linear CPU merger requires float64.
    masses = [[1, 1, 3], [2, 3]]
    expected_rows = [spectrum(mz) for mz in masses]
    if dtype == np.int32:
        rows = [SimpleNamespace(peaks=SimpleNamespace(mz=s.peaks.mz.astype(dtype),
                                                      intensities=s.peaks.intensities.astype(dtype)), get=s.get)
                for s in expected_rows]
    else:
        rows = [spectrum(mz, dtype=dtype) for mz in masses]
    kwargs = {"bin_width": 0.5} if cls is gpu.CudaBinnedEmbeddingSimilarity else {}
    assert_scores_equal(cls(**kwargs).matrix(rows), getattr(cpu, cls.__name__[4:])(**kwargs).matrix(expected_rows))


@pytest.mark.github_ci
@pytest.mark.parametrize("batch_size", [1, 2])
def test_directional_shift_never_mirrors(batch_size):
    rows = [spectrum([50]), spectrum([60])]
    sim = gpu.CudaCosineGreedy(shift=10, batch_size=batch_size)
    expected = [[0., 0.], [1., 0.]]
    for scores in (sim.matrix(rows), sim.sparse_matrix(rows),
                   sim.sparse_matrix(rows, idx_row=[0, 1, 1], idx_col=[1, 0, 0])):
        np.testing.assert_array_equal(scores.to_array("score"), expected)
        np.testing.assert_array_equal(scores.to_array("matches"), expected)


@pytest.mark.parametrize("cls", [*GREEDY, gpu.CudaModifiedCosineLinear])
def test_cpu_recovery_keeps_match_past_device_limit(cls, monkeypatch):
    n = 2049 if cls is gpu.CudaModifiedCosineLinear else 8193
    a, b = spectrum(np.arange(1, n + 1), n + 20), spectrum([n], n + 20)
    sim = cls(noise_cutoff=None)
    expected = getattr(cpu, cls.__name__[4:])(noise_cutoff=None).pair(a, b)
    assert expected["matches"] == 1
    calls = []
    recover = sim._recover

    def observed(left, right, i, j):
        calls.append((i, j))
        return recover(left, right, i, j)

    monkeypatch.setattr(sim, "_recover", observed)
    result = sim.sparse_matrix([a], [b], idx_row=[0], idx_col=[0])
    assert calls == [(0, 0)]
    assert result.to_array("score").item() == pytest.approx(expected["score"], rel=1e-12)
    assert result.to_array("matches").item() == 1


@pytest.mark.github_ci
def test_cpu_only_and_optional_dependency_isolation():
    # New interpreter: Numba reads simulator configuration at import time.
    code = """
import sys
sys.modules['chemap'] = None
import simms
import simms.similarity as gpu
import numpy as np
import torch
from matchms import Spectrum
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
assert not torch.cuda.is_available()
s = Spectrum(np.array([1.]), np.array([1.]), {
    'precursor_mz': 100., 'smiles': 'CCO', 'inchikey': 'LFQSCWFLJHTTHZ-UHFFFAOYSA-N'})
for cls in (gpu.CudaCosineGreedy, gpu.CudaModifiedCosineGreedy, gpu.CudaNeutralLossesCosine,
            gpu.CudaEntropyGreedy, gpu.CudaCosineLinear, gpu.CudaModifiedCosineLinear):
    for score in (cls().matrix, cls().sparse_matrix):
        try:
            score([s])
        except RuntimeError as exc:
            assert 'requires CUDA' in str(exc) and 'NUMBA_ENABLE_CUDASIM=1' in str(exc)
        else:
            raise AssertionError(cls)
assert gpu.CudaBinnedEmbeddingSimilarity().pair(s, s) == 1
assert gpu.CudaFingerprintSimilarity().pair([2, 0], [1, 0]) == 0.5
try:
    gpu.CudaFingerprintSimilarity(GetMorganGenerator()).matrix([s])
except ImportError as exc:
    assert 'chemap' in str(exc)
else:
    raise AssertionError('missing optional dependency')
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.pop("NUMBA_ENABLE_CUDASIM", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.github_ci
def test_sample_helpers(tmp_path, monkeypatch, mgf):
    monkeypatch.chdir(tmp_path)
    payload = mgf.read_bytes()
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield payload[:8]
            if len(calls) == 1:
                raise ConnectionError("interrupted download")
            yield payload[8:]

    def get(url, **kwargs):
        calls.append(url)
        return Response()

    monkeypatch.setattr("simms.utils.requests.get", get)
    with pytest.raises(ConnectionError):
        download("pesticides.mgf")
    assert not list((tmp_path / "data/downloads").iterdir())
    path = download("pesticides.mgf")
    assert download("pesticides.mgf") == path and len(calls) == 2
    assert len(list(load_from_mgf(path))) == 3
    assert process_spectrum(next(load_from_mgf(path))) is None
    result = process_spectrum(spectrum([1, 20, 30, 40, 50, 60, 1100]))
    np.testing.assert_array_equal(result.peaks.mz, [20, 30, 40, 50, 60])
    assert result.peaks.intensities.max() == 1


@pytest.mark.github_ci
@pytest.mark.parametrize("cls", METHODS)
def test_configuration_with_numpy_parameters(cls):
    kwargs = parameters(cls)
    if cls is gpu.CudaFingerprintSimilarity:
        kwargs.update(folded_weights=np.arange(64, dtype=np.float32), count=np.bool_(True))
    elif cls is gpu.CudaBinnedEmbeddingSimilarity:
        kwargs["bin_width"] = np.float32(0.5)
    else:
        kwargs["noise_cutoff"] = np.float32(0.01)
    sim = cls(**kwargs)
    config = json.loads(json.dumps(sim.to_dict()))
    del config["__Similarity__"]
    restored = cls(**config)
    rows = [spectrum([50]), spectrum([50, 77], compound=1)]
    assert_scores_equal(restored.matrix(rows), sim.matrix(rows), atol=0)


@pytest.mark.github_ci
@pytest.mark.parametrize("count", [False, True])
def test_unfolded_fingerprint_scores(count):
    pytest.importorskip("chemap")
    from rdkit import Chem

    gen = GetMorganGenerator(radius=2)
    kwargs = {"unfolded_weights": {2246728737: np.float32(2.5)}} if count else {}
    sim = gpu.CudaFingerprintSimilarity(gen, count=count, folded=False, **kwargs)
    config = json.loads(json.dumps(sim.to_dict()))
    del config["__Similarity__"]
    sim = gpu.CudaFingerprintSimilarity(**config)
    rows = [spectrum([50], compound=i) for i in range(3)]
    features = [gen.GetSparseCountFingerprint(Chem.MolFromSmiles(smiles)).GetNonzeroElements()
                for smiles, _ in CHEMICALS]
    ids = sorted(set().union(*features))
    vectors = np.array([[row.get(i, 0) for i in ids] for row in features])
    if count:
        vectors = vectors * [kwargs["unfolded_weights"].get(i, 1.) for i in ids]
    else:
        vectors = vectors.astype(bool)
    expected = np.minimum(vectors[:, None], vectors).sum(axis=2) / np.maximum(vectors[:, None], vectors).sum(axis=2)
    np.testing.assert_allclose(sim.matrix(iter(rows)).to_array(), expected)
    np.testing.assert_allclose(sim.sparse_matrix(iter(rows[:2]), iter(rows[1:])).to_array(), expected[:2, 1:])
    assert sim.matrix([], rows).shape == (0, 3)


@pytest.mark.github_ci
def test_nonfingerprint_scores_without_chemap():
    code = """
import sys
sys.modules["chemap"] = None
import simms
import simms.similarity as gpu
import numpy as np
from matchms import Spectrum
s = Spectrum(np.array([1.]), np.array([1.]), {"precursor_mz": 100.})
for name in gpu.__all__:
    if name == "CudaMyopicMCES":
        assert np.isnan(gpu.CudaMyopicMCES().matrix([s]).to_array("score").item())
    elif name not in ("CudaFingerprintSimilarity", "CudaModifiedCosine"):
        scores = getattr(gpu, name)().matrix(iter([s]), progress_bar=False)
        assert scores.to_array("score").item() == 1., name
"""
    subprocess.run([sys.executable, "-c", code], check=True)
