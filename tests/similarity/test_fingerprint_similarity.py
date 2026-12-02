import numpy as np
import pytest
import torch
from matchms import Fingerprints, Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.similarity import FingerprintSimilarity
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse

from simms.similarity import CudaFingerprintSimilarity
from simms.similarity import vector_similarity_functions as vectors
from simms.utils import get_device


def spectra():
    def row(smiles, key=None):
        inchikey = key or Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
        return Spectrum(
            np.array([1.0]),
            np.array([1.0]),
            metadata={"smiles": smiles, "inchikey": inchikey},
            metadata_harmonization=False,
        )

    return [row("CCO"), row("CCCC"), row("CCO"), row("C", key="invalid"), row("CCCO")]


def generator():
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=64)


@pytest.mark.github_ci
@pytest.mark.parametrize("count,csr", [(False, False), (True, True), (True, False), (False, True)])
@pytest.mark.parametrize("metric", ["cosine", "tanimoto"])
def test_matchms_generated_and_stored_fingerprints(count, csr, metric):
    pytest.importorskip("chemap")
    data = spectra()
    source = SpectraCollection(data)
    gen = generator()
    kwargs = dict(similarity_measure=metric, count=count, return_csr=csr)
    cpu = FingerprintSimilarity(gen, **kwargs)
    gpu = CudaFingerprintSimilarity(gen, **kwargs, batch_size=2)
    expected = cpu.matrix(data, progress_bar=False).to_array()
    scores = gpu.matrix(source)
    assert isinstance(scores, Scores)
    assert scores.shape == (3, 3) and scores.score_fields == ("score",)
    assert scores.to_array().dtype == np.float64
    np.testing.assert_allclose(scores.to_array(), expected, atol=2e-7)

    a = Fingerprints(gen, count=count, return_csr=csr)
    a.compute_fingerprints(data)
    b = Fingerprints(gen, count=count, return_csr=not csr)
    b.compute_fingerprints([data[4], data[0]])
    assert a.fingerprint_count == 3 and b.fingerprint_count == 2
    expected = cpu.matrix(fingerprints_1=a, fingerprints_2=b).to_array()
    np.testing.assert_allclose(gpu.matrix(fingerprints_1=a, fingerprints_2=b).to_array(), expected, atol=2e-7)
    np.testing.assert_allclose(calculate_scores(a, b, gpu).to_array(), expected, atol=2e-7)
    assert gpu.pair(data[0], data[4]) == pytest.approx(expected[0, 0], abs=2e-7)
    assert gpu.fingerprint_generator is gen


@pytest.mark.github_ci
@pytest.mark.parametrize("metric", ["tanimoto", "jaccard", "cosine", "dice"])
@pytest.mark.parametrize("counts", [False, True])
def test_precomputed_arrays_pair_sparse_and_tiling(metric, counts, monkeypatch):
    a = np.array([[0, 0, 0], [1, 2, 4], [3, 2, 0], [1, 0, 2], [1, 1, 1]])
    b = np.array([[3, 1, 2], [0, 0, 0], [2, 4, 0]])
    if not counts:
        a, b = a > 0, b > 0
    af, bf = a.astype(float), b.astype(float)
    common = np.minimum(af[:, None], bf).sum(axis=2)
    union = np.maximum(af[:, None], bf).sum(axis=2)
    if metric == "cosine":
        norm = np.linalg.norm(af, axis=1)[:, None] * np.linalg.norm(bf, axis=1)
        expected = np.divide(af @ bf.T, norm, where=norm != 0, out=np.zeros_like(union))
    elif metric == "dice":
        total = common + union
        expected = np.divide(2 * common, total, where=total != 0, out=np.zeros_like(union))
    else:
        expected = np.divide(common, union, where=union != 0, out=np.ones_like(union))

    gpu = CudaFingerprintSimilarity(similarity_measure=metric, batch_size=2)
    tile = vectors._similarity_tile
    visited = []

    def observed(left, right, measure):
        visited.append((len(left), len(right)))
        assert left.device.type == right.device.type == get_device()
        return tile(left, right, measure)

    monkeypatch.setattr(vectors, "_similarity_tile", observed)
    tensor = gpu.matrix(torch.tensor(a, device=get_device()), sparse.csr_array(b), array_type="torch")
    assert tensor.device.type == get_device() and tensor.dtype == torch.float64
    np.testing.assert_allclose(tensor.cpu(), expected, atol=1e-14)
    assert visited == [(2, 2), (2, 1), (2, 2), (2, 1), (1, 2), (1, 1)]
    computed = gpu.matrix(sparse.csr_matrix(a), sparse.csr_matrix(b), array_type="numpy")
    np.testing.assert_allclose(computed, expected, atol=1e-14)
    assert gpu.pair(a[0], b[1]) == expected[0, 1]
    assert gpu.pair(a[1], sparse.csr_matrix(b[:1])) == pytest.approx(expected[1, 0])

    restricted = gpu.sparse_matrix(
        fingerprints_1=a, fingerprints_2=b, idx_row=[1, 4], idx_col=[0, 2], score_filter=lambda x: x >= 0.3
    )
    assert restricted.is_sparse
    retained = np.zeros_like(expected)
    for i, j in [(1, 0), (4, 2)]:
        if expected[i, j] >= 0.3:
            retained[i, j] = expected[i, j]
    np.testing.assert_allclose(restricted.to_array(), retained)


@pytest.mark.github_ci
def test_empty_sparse_rows_wide_csr_and_precision():
    # An unfolded feature identifier can be much larger than device memory.
    x = sparse.csr_matrix(([2.0, 3.0], ([0, 2], [2**32, 2**32])), shape=(3, 2**32 + 1))
    gpu = CudaFingerprintSimilarity(batch_size=1, precision="float32")
    result = gpu.sparse_matrix(x).to_array()
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[1, 0, 2 / 3], [0, 1, 0], [2 / 3, 0, 1]])
    assert gpu.matrix(np.zeros((2, 0))).to_array().tolist() == [[1, 1], [1, 1]]
    config = CudaFingerprintSimilarity(generator(), scaling="log", count=True).to_dict()
    assert config.pop("__Similarity__") == "CudaFingerprintSimilarity"
    assert CudaFingerprintSimilarity(**config).fingerprint_config_kwargs == {"scaling": "log"}


@pytest.mark.github_ci
def test_invalid_metadata_and_input_contract():
    gen = generator()
    invalid = [spectra()[3]]
    if pytest.importorskip("chemap", reason="chemap required for generator-backed Fingerprints"):
        for sim in [FingerprintSimilarity(gen), CudaFingerprintSimilarity(gen)]:
            with pytest.raises(ValueError, match="container is empty"):
                sim.matrix(invalid)
            with pytest.raises(ValueError, match="Provide either"):
                sim.matrix(invalid, fingerprints_1=Fingerprints(gen))
    gpu = CudaFingerprintSimilarity()
    with pytest.raises(ValueError, match="2D"):
        gpu.matrix(np.arange(3))
    with pytest.raises(ValueError, match="same number of features"):
        gpu.matrix(np.ones((2, 4)), np.ones((2, 5)))
    with pytest.raises(ValueError, match="score field"):
        gpu.matrix(np.ones((2, 4)), score_fields=["matches"])
