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
    module = importlib.import_module("simms.similarity.CudaMyopicMCES")
    original = module.solve_milp
    calls = []

    def observed(a, b, threshold):
        calls.append((a.key, b.key))
        return original(a, b, threshold)

    monkeypatch.setattr(module, "solve_milp", observed)
    s = CudaMyopicMCES(None, batch_size=1, **config)
    a, b = "C1CCCCC1", "C1CC1.C1CC1"
    result = s.sparse_matrix([a, b, a], idx_row=[0, 1], idx_col=[1, 2], max_distance=4, exact_only=True)
    assert sorted(result.to_coo("score").data) == [4.] * 4
    assert len(calls) == 1
    s = CudaMyopicMCES(1, **config)
    assert s.pair(a, b).item() == (1, False)
    assert len(calls) == 2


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
