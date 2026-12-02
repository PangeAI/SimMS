import numpy as np
import pytest
from matchms import SpectraCollection, calculate_scores
from matchms.similarity import CosineGreedy

from simms import PeakArrays
from simms.similarity import CudaCosineGreedy
from tests.utils import assert_scores_equal


@pytest.mark.github_ci
def test_readme_quickstart(pesticides):
    refs, queries = SpectraCollection(pesticides[:4]), SpectraCollection(pesticides[2:5])
    sim = CudaCosineGreedy()
    actual = calculate_scores(refs, queries, sim)
    expected = calculate_scores(list(refs), list(queries), CosineGreedy())
    assert_scores_equal(actual, expected)
    tensor = sim.matrix(PeakArrays.from_spectra(refs), PeakArrays.from_spectra(queries), array_type="torch")
    np.testing.assert_array_equal(tensor[0].cpu(), expected.to_array("score"))
    np.testing.assert_array_equal(tensor[1].cpu(), expected.to_array("matches"))
