import numpy as np
import pytest
import torch
from matchms import Scores, SpectraCollection, Spectrum, calculate_scores
from matchms.similarity import BinnedEmbeddingSimilarity

from simms import PeakArrays
from simms.similarity.CudaBinnedEmbeddingSimilarity import CudaBinnedEmbeddingSimilarity
from simms.utils import get_device


def data():
    def row(mz, intensity):
        return Spectrum(np.asarray(mz, float), np.asarray(intensity, float), metadata_harmonization=False)

    return [
        row([0, 0.24, 0.25, 1.125, 1.25], [4, 9, 1, 16, 100]),
        row([], []),
        row([0.25, 0.5], [0, 0]),
        row([0.25, 0.75, 1], [1, 9, 4]),
        row([2], [5]),
    ]


@pytest.mark.github_ci
@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
@pytest.mark.parametrize("container", ["spectra", "collection", "peaks"])
def test_embeddings_scores_and_sparse(metric, container):
    spectra = data()
    source = {
        "spectra": spectra,
        "collection": SpectraCollection(spectra),
        "peaks": PeakArrays.from_spectra(spectra),
    }[container]
    cpu_data = source if container == "collection" else spectra
    kwargs = dict(similarity=metric, max_mz=1.125, bin_width=0.25, intensity_power=0.5)
    cpu = BinnedEmbeddingSimilarity(**kwargs)
    gpu = CudaBinnedEmbeddingSimilarity(**kwargs, batch_size=2)
    assert cpu.n_bins == gpu.n_bins == 5
    embedding = gpu.compute_embeddings(source)
    np.testing.assert_allclose(embedding, cpu.compute_embeddings(cpu_data), atol=1e-14)
    np.testing.assert_allclose(embedding[0], [1, 0.2, 0, 0, 0.8])
    expected = cpu.matrix(cpu_data, progress_bar=False).to_array()
    scores = calculate_scores(source, source, gpu)
    assert isinstance(scores, Scores)
    assert scores.score_fields == ("score",)
    assert scores.to_array().dtype == np.float64
    np.testing.assert_allclose(scores.to_array(), expected, atol=1e-14)
    np.testing.assert_allclose(gpu.sparse_matrix(source).to_array(), expected, atol=1e-14)
    tensor = gpu.matrix(source, array_type="torch")
    assert tensor.device.type == get_device() and tensor.dtype == torch.float64
    np.testing.assert_allclose(tensor.cpu(), expected, atol=1e-14)
    assert gpu.pair(spectra[0], spectra[3]) == pytest.approx(cpu.pair(spectra[0], spectra[3]))
    assert gpu.to_dict() == {
        "__Similarity__": type(gpu).__name__,
        **kwargs,
        "batch_size": 2,
        "precision": "float64",
    }


@pytest.mark.github_ci
def test_bin_boundaries_and_rectangular_float32():
    mz = np.array([-0.01, 0, 0.3, 0.6, 0.9, 1.0, 1.01])
    x = np.arange(1.0, len(mz) + 1)
    spectra = [Spectrum(mz, x, metadata_harmonization=False)] + data()[1:]
    kwargs = dict(bin_width=0.1, max_mz=1.0)
    cpu = BinnedEmbeddingSimilarity(**kwargs)
    gpu = CudaBinnedEmbeddingSimilarity(**kwargs, precision="float32", batch_size=2)
    np.testing.assert_allclose(
        gpu.compute_embeddings(iter(spectra)), cpu.compute_embeddings(spectra), atol=1e-7
    )
    actual = gpu.matrix(spectra[:2], spectra, array_type="numpy")
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, cpu.matrix(spectra[:2], spectra).to_array(), atol=1e-7)
    filtered = gpu.sparse_matrix(
        spectra[:2], spectra, idx_row=[0, 1], idx_col=[0, 2], score_filter=lambda s: s > 0.5
    )
    assert filtered.is_sparse
    assert filtered.to_coo().nnz == 1
    assert gpu.matrix([], spectra).shape == (0, len(spectra))


@pytest.mark.github_ci
@pytest.mark.parametrize(
    "kwargs",
    [{"bin_width": 0}, {"max_mz": -1}, {"similarity": "other"}, {"batch_size": 0}, {"precision": "int32"}],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CudaBinnedEmbeddingSimilarity(**kwargs)


@pytest.mark.github_ci
def test_nonpositive_bins_and_near_zero_cosine():
    data = [
        Spectrum(np.array([0.25]), np.array([value]), metadata_harmonization=False)
        for value in [-1e-18, -0.5, 0.0]
    ]
    cpu = BinnedEmbeddingSimilarity(max_mz=0.5)
    gpu = CudaBinnedEmbeddingSimilarity(max_mz=0.5, batch_size=2)
    np.testing.assert_array_equal(gpu.compute_embeddings(data), cpu.compute_embeddings(data))
    np.testing.assert_allclose(gpu.matrix(data).to_array(), cpu.matrix(data).to_array(), atol=0)
