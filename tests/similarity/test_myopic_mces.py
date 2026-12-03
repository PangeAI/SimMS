# SPDX-License-Identifier: MIT
"""MCES distances are weighted edit costs; exact zero is a meaningful sparse entry."""
import importlib
import json
from itertools import islice

import numpy as np
import pytest
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.importing import load_from_mgf
from numba import cuda
from rdkit import Chem

from simms import MolecularGraphs
from simms.similarity import CudaMyopicMCES


def spectrum(**metadata):
    return Spectrum(np.array([80.]), np.array([1.]), metadata, metadata_harmonization=False)


@pytest.mark.github_ci
@pytest.mark.parametrize("a,b,distance", [
    ("CC", "CC", 0), ("CC", "NN", 2), ("C#N", "C=N", 1), ("C#N", "CN", 2),
    ("c1ccccc1", "C1CCCCC1", 3), ("c1ccccc1", "C=C", 8),
    ("c1ccoc1", "C1CCOC1", 2.5), ("CC.CC", "CCOCC", 2), ("CC.[Na+]", "CC.O", 0),
    ("[He]", "[Na+].[Cl-]", 0), ("C", "CC", 1),
    ("CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", 4),
    ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", "Cn1c(=O)c2[nH]cnc2n(C)c1=O", 1),
    ("NC(CO)C(=O)O", "CC(O)C(N)C(=O)O", 1),
])
def test_exact_pairs(a, b, distance):
    actual = CudaMyopicMCES(threshold=None).pair(a, b)
    assert actual.shape == ()
    assert actual.dtype == np.dtype([("score", np.float64), ("exact", np.bool_)])
    assert actual.item() == (distance, True)


@pytest.mark.github_ci
def test_threshold_contract():
    assert CudaMyopicMCES(threshold=2).pair("CC", "NN").item() == (2, True)
    a, b = "C1CCCCC1", "C1CC1.C1CC1"  # same neighborhoods, different cycle topology
    for stronger in (False, True):
        assert CudaMyopicMCES(1, stronger).pair(a, b).item() == (1, False)
    a, b = "CCCCCCCCCCC", "N#N"
    assert CudaMyopicMCES().pair(a, b).item() == (13, False)
    assert CudaMyopicMCES(always_stronger_bound=False).pair(a, b).item() == (10, False)
    assert CudaMyopicMCES(None).pair(a, b).item() == (13, True)


@pytest.mark.github_ci
@pytest.mark.parametrize("config", [{"max_frames": 1}, {"max_gpu_atoms": 4}])
def test_proven_fallback_before_filter(config, monkeypatch):
    # A tight DFS budget and a low CUDA atom limit can change the route,
    # but every unique pair still needs a proof before expanding duplicates.
    module = importlib.import_module("simms.similarity._mces_engine")
    original = module.front
    seen = []

    def observed(library, left, right, *args):
        seen.extend(zip(left, right))
        return original(library, left, right, *args)

    monkeypatch.setattr(module, "front", observed)
    s = CudaMyopicMCES(None, batch_size=1, **config)
    a, b = "C1CCCCC1", "C1CC1.C1CC1"
    result = s.sparse_matrix([a, b, a], idx_row=[0, 1], idx_col=[1, 2], max_distance=4, exact_only=True)
    assert sorted(result.to_coo("score").data) == [4.] * 4
    assert len(seen) == 1
    s = CudaMyopicMCES(1, **config)
    assert s.pair(a, b).item() == (1, False)
    assert len(seen) == 2


@pytest.mark.github_ci
def test_containers_calculate_scores_and_roundtrip(tmp_path, monkeypatch):
    spectra = [spectrum(smiles="C(C)O"), spectrum(smiles="bad", inchi="InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"),
               spectrum(smiles="CC"), spectrum()]
    graphs = MolecularGraphs.from_spectra(SpectraCollection(spectra))
    np.testing.assert_array_equal(graphs.index, [0, 0, 1, -1])
    assert MolecularGraphs.from_spectra(graphs) is MolecularGraphs.from_mols(graphs) is graphs
    s = CudaMyopicMCES(batch_size=2)
    expected = [[0, 0, 1, np.nan], [0, 0, 1, np.nan], [1, 1, 0, np.nan], [np.nan] * 4]
    direct = calculate_scores(spectra, iter(spectra), s)
    np.testing.assert_equal(direct.to_array("score"), expected)
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda *_: pytest.fail("reparsed a prepared graph"))
    dense = s.matrix(graphs, array_type="numpy")
    np.testing.assert_equal(dense["score"], expected)
    np.testing.assert_equal(dense["exact"], np.isfinite(expected))
    for result in (direct, s.sparse_matrix(graphs)):
        path = tmp_path / "distances.npz"
        result.save(path)
        loaded = Scores.load(path)
        np.testing.assert_equal(loaded.to_array("score"), expected)
        np.testing.assert_equal(loaded.to_array("exact"), dense["exact"])


@pytest.mark.github_ci
def test_sparse_zero_projection_and_torch():
    s = CudaMyopicMCES(1.5, False)
    mols = [Chem.MolFromSmiles(x) for x in ("CC", "NN", "CCC")]
    g = MolecularGraphs.from_mols(mols)
    assert s.pair(g.from_smiles(["CC"]), mols[1]).item() == (1.5, False)
    r = s.sparse_matrix(g, idx_row=[1, 0, 2, 2], idx_col=[0, 0, 0, 0], max_distance=1.5,
                        exact_only=True, score_filter=lambda v: v["exact"], score_fields="score")
    coo = r.to_coo()
    assert sorted(zip(coo.row, coo.col, coo.data)) == [(0, 0, 0), (0, 2, 1), (2, 0, 1)]
    dense = s.matrix(mols, score_fields=("exact", "score"), array_type="torch")
    assert dense.is_cuda == (not cuda.config.ENABLE_CUDASIM)
    np.testing.assert_array_equal(dense[0].cpu(), [[1, 0, 1], [0, 1, 0], [1, 0, 1]])
    np.testing.assert_array_equal(dense[1].cpu(), [[0, 1.5, 1], [1.5, 0, 1.5], [1, 1.5, 0]])
    assert r.score_fields == ("score",)
    params = json.loads(json.dumps(s.to_dict()))
    assert params.pop("__Similarity__") == "CudaMyopicMCES"
    assert CudaMyopicMCES(**params).to_dict() == s.to_dict()


@pytest.mark.github_ci
def test_coordinates_empty_and_invalid():
    s = CudaMyopicMCES()
    assert s.matrix([], ["CC"]).shape == (0, 1)
    assert s.sparse_matrix(["C"], [], idx_row=[], idx_col=[]).shape == (1, 0)
    for invalid in ("", None, "not-smiles"):
        score = s.pair(invalid, "C")
        assert np.isnan(score["score"]) and not score["exact"]
    for row, col, error in [([1], [0], ValueError), ([-1], [0], ValueError),
                            ([0.5], [0], TypeError), ([0], None, ValueError)]:
        with pytest.raises(error):
            s.sparse_matrix(["C"], idx_row=row, idx_col=col)


def test_mgf_generator():
    from simms.utils import download

    mgf = load_from_mgf(download("pesticides.mgf"))
    graphs = MolecularGraphs.from_spectra(islice(mgf, 4))
    assert len(graphs) == 4
    actual = CudaMyopicMCES().matrix(islice(load_from_mgf(download("pesticides.mgf")), 4))
    expected = CudaMyopicMCES().matrix(graphs)
    np.testing.assert_equal(actual.to_array("score"), expected.to_array("score"))
    assert (actual.to_array("score").diagonal() == 0).all()


@pytest.mark.github_ci
def test_cpu_only_message(monkeypatch):
    import torch

    monkeypatch.setattr(cuda.config, "ENABLE_CUDASIM", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NUMBA_ENABLE_CUDASIM=1"):
        CudaMyopicMCES()


@pytest.mark.github_ci
def test_same_atom_degrees_different_neighbor_elements():
    assert CudaMyopicMCES(1).pair("CO.CO", "CC.OO").item() == (4, False)
    assert CudaMyopicMCES(1, False).pair("CO.CO", "CC.OO").item() == (1, False)


@pytest.mark.github_ci
def test_rdkit_bond_orders_survive_deduplication():
    aromatic = Chem.MolFromSmiles("c1ccccc1")
    alternating = Chem.Mol(aromatic)
    Chem.Kekulize(alternating, clearAromaticFlags=False)
    graphs = MolecularGraphs.from_mols([aromatic, alternating, aromatic])
    np.testing.assert_equal(graphs.index, [0, 1, 0])
    assert set(graphs.graphs[0].adjacency.ravel()) == {0, 3}
    assert set(graphs.graphs[1].adjacency.ravel()) == {0, 2, 4}
    assert CudaMyopicMCES().pair(aromatic, alternating).item() == (3, True)


def test_above_default_atom_limit_and_torch_stream():
    import torch

    chain = "C" * 65
    for cap in (64, 65):
        s = CudaMyopicMCES(None, max_gpu_atoms=cap)
        assert s.pair(chain, "CC").item() == (63, True)
    if not cuda.config.ENABLE_CUDASIM:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            tensor = CudaMyopicMCES(None, max_frames=1).matrix(
                ["C1CCCCC1"], ["C1CC1.C1CC1"], array_type="torch", progress_bar=False
            )
            np.testing.assert_equal(tensor.cpu().numpy().ravel(), [4, 1])


@pytest.mark.github_ci
@pytest.mark.parametrize("threshold", [0., 2., 5., 7.5, 10., 10.2, 15., 20., 50., None])
@pytest.mark.parametrize("stronger", [True, False])
def test_upstream_contract(threshold, stronger):
    pytest.importorskip("myopic_mces")
    from myopic_mces.myopic_mces import MCES

    pairs = [("CC", "NN"), ("C#N", "C=N"), ("c1ccoc1", "C1CCOC1"),
             ("ClCCl", "BrCBr"), ("C1CCCCC1", "C1CC1.C1CC1"),
             ("CC.CC", "CCC"), ("C#CC#C", "N#CC#N"), ("CO.CO", "CC.OO"),
             ("C" * 12, "N")]
    s = CudaMyopicMCES(threshold, stronger, backend="cpu")
    left, right = zip(*pairs)
    idx = np.arange(len(pairs))
    result = s.sparse_matrix(left, right, idx, idx, progress_bar=False)
    for (a, b), score, exact in zip(pairs, result.to_coo("score").data, result.to_coo("exact").data):
        _, expected, _, mode = MCES(a, b, threshold=-1 if threshold is None else threshold,
                                    always_stronger_bound=stronger, solver="COIN_CMD", solver_options={"msg": False})
        if mode != 1 and not stronger:
            expected = threshold
        assert (score, exact) == pytest.approx((expected, mode == 1), abs=1e-7)


@pytest.mark.github_ci
@pytest.mark.parametrize("backend", ["cpu", "cuda", "auto"])
def test_sparse_contracts_and_backend(backend):
    mols = ["CC", "NN", "CCC", None, "CC"]
    scorer = CudaMyopicMCES(2., backend=backend)
    scores = scorer.matrix(mols, array_type="numpy")
    assert json.loads(json.dumps(scorer.to_dict()))["backend"] == backend
    tensor = scorer.matrix(mols, score_fields=("exact", "score"), array_type="torch")
    assert tensor.is_cuda == (backend != "cpu" and not cuda.config.ENABLE_CUDASIM)
    np.testing.assert_equal(tensor.cpu().numpy()[1], scores["score"])
    for maximum, only_exact in [(None, False), (None, True), (1.5, False), (2., False), (3., True)]:
        mask = np.ones(scores.shape, bool)
        if only_exact:
            mask &= scores["exact"]
        if maximum is not None:
            mask &= scores["score"] <= maximum
        coo = scorer.sparse_matrix(mols, max_distance=maximum, exact_only=only_exact).to_coo("score")
        assert sorted(zip(coo.row, coo.col)) == list(zip(*np.nonzero(mask)))
        np.testing.assert_equal(coo.data, scores["score"][coo.row, coo.col])
    # An explicit pair of axes preserves coordinate direction, even if aliased.
    assert scorer.sparse_matrix(mols, mols, [0], [2]).to_coo("score").nnz == 1
    assert scorer.sparse_matrix(mols, idx_row=[0], idx_col=[2]).to_coo("score").nnz == 2
    class Filtered(CudaMyopicMCES):
        def keep_score(self, record):
            return record["exact"] and record["score"] == 1
    projected = Filtered(backend=backend).sparse_matrix(mols, score_fields="score")
    np.testing.assert_equal(projected.to_coo().data, np.ones(4))


@pytest.mark.github_ci
def test_without_cuda(monkeypatch):
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    for backend in ("cpu", "auto"):
        scorer = CudaMyopicMCES(backend=backend)
        assert scorer.device is None and scorer.pair("ClCl", "Cl").item() == (1., True)
    with pytest.raises(RuntimeError):
        CudaMyopicMCES(backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        CudaMyopicMCES(backend="invalid")


@pytest.mark.github_ci
def test_dynamic_graph_size_and_histogram_counts():
    s = CudaMyopicMCES(backend="cpu")
    chain = "C" * 200  # 398 directed edges
    assert s.pair(chain, "CC").item() == (198., False)
    assert CudaMyopicMCES(None, backend="cpu").pair(chain, "C=C").item() == (199., True)
    # Repeated disjoint bonds produce histogram channel counts greater than 255.
    disjoint = ".".join(["CC"] * 130)
    close = disjoint + ".C"
    assert s.sparse_matrix([disjoint], [close], exact_only=True).to_coo("score").data.tolist() == [0.]
    assert s.pair(Chem.Mol(), "CC").item() == (1., True)
    assert s.pair(Chem.Mol(), Chem.Mol()).item() == (0., True)
    for bad in [-1., np.nan, np.inf]:
        with pytest.raises(ValueError, match="threshold"):
            CudaMyopicMCES(bad, backend="cpu")


# GNPS axes (805, 14) and (680, 389). The LP can fractionally preserve a
# cycle in a forest, although every integer injection must drop a ring edge.
@pytest.mark.parametrize("left,right,expected", [
    ("C=CCCCCCCCCCC(=O)NC(Cc1ccccc1)C(=O)O", "CCCCCCC=CCCCCCCCCC(=O)NCC(=O)O", (10., True)),
    ("CCCCCCCCC=CCCCCCCCC(=O)NCc1ccccc1", "CCCCCCCCC=CCCCCCCCCCCCCCC(=O)O", (10., False)),
])
def test_ring_integrality_gap(left, right, expected):
    assert CudaMyopicMCES(backend="cpu").pair(left, right).item() == expected


@pytest.mark.github_ci
def test_explicit_symmetric_axes():
    scorer = CudaMyopicMCES(backend="cpu")
    axes = ["CC", "CCO"]
    result = scorer.sparse_matrix(axes, list(axes), idx_row=[0], idx_col=[1], is_symmetric=True)
    assert sorted(zip(result.to_coo("score").row, result.to_coo("score").col)) == [(0, 1), (1, 0)]
    with pytest.raises(ValueError, match="identical molecular axes"):
        scorer.matrix(axes, ["N", "Cl"], is_symmetric=True)


@pytest.mark.github_ci
def test_oriented_milp_and_concurrent_calls():
    from concurrent.futures import ThreadPoolExecutor
    from simms.similarity._mces_milp import solve_milp

    # Both sides contain cycles, so the forest disjunction cannot settle this.
    a, b = MolecularGraphs.from_smiles(["C1CCCCC1", "C1CC1.C1CC1"]).graphs
    assert solve_milp(a, b, None) == (4., True)
    assert solve_milp(a, b, 3.5) == (3.5, False)
    assert solve_milp(b, a, 4.) == (4., True)
    scorer = CudaMyopicMCES(2.)
    def run(pair):
        return scorer.sparse_matrix([pair[0]], [pair[1]], exact_only=True,
                                    progress_bar=False).to_coo("score").data.tolist()
    with ThreadPoolExecutor(2) as pool:
        actual = list(pool.map(run, [("CC", "NN"), ("CCCC", "N"), ("C", "C")]))
    assert actual == [[2.], [], [0.]]


@pytest.mark.github_ci
def test_histogram_word_boundaries_and_wide_counts():
    from simms.similarity._mces_search import cpu_screen, device_features, screen_kernel

    for large_count, expect_packed in [(3, True), (1024, False)]:
        hist = np.zeros((4, 64), np.uint16)
        hist[0, :32] = 1
        hist[1, 31:33] = large_count
        hist[2, 32:] = 1
        hist[3] = hist[0]
        features, packed = device_features(hist)
        assert packed == expect_packed
        weights = hist.sum(axis=1, dtype=np.int64) // 2
        left, right = np.indices((4, 4), dtype=np.int32).reshape(2, -1)
        device = [cuda.to_device(x) for x in (left, right, weights, features)]
        keep = cuda.device_array(16, np.bool_)
        for limit in (0., 2., 10.2, 32.):
            screen_kernel[1, 16](*device, packed, limit, keep)
            np.testing.assert_equal(keep.copy_to_host(), cpu_screen(left, right, weights, hist, limit))
