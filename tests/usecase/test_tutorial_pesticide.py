import numpy as np
from matchms import calculate_scores
from matchms.filtering import default_filters, normalize_intensities, reduce_to_number_of_peaks
from matchms.similarity import CosineGreedy

from simms.similarity import CudaCosineGreedy
from tests.utils import assert_scores_equal


def test_tutorial_pesticide(pesticides):
    spectra = [
        reduce_to_number_of_peaks(normalize_intensities(default_filters(s)), n_max=1024) for s in pesticides
    ]
    expected = calculate_scores(spectra, None, CosineGreedy())
    actual = calculate_scores(spectra, None, CudaCosineGreedy(batch_size=32))
    assert_scores_equal(actual, expected)
    query = 15
    cpu_column, gpu_column = [r.to_array("score")[:, query] for r in (expected, actual)]
    cpu_order = np.argsort(-cpu_column, kind="stable")
    gpu_order = np.argsort(-gpu_column, kind="stable")
    cpu_refs = [spectra[i].get("spectrum_id") for i in cpu_order if i != query]
    gpu_refs = [spectra[i].get("spectrum_id") for i in gpu_order if i != query]
    assert all(cpu_refs) and gpu_refs[:20] == cpu_refs[:20]
