import numpy as np
import pytest
from matchms.similarity import CosineGreedy
from scipy.sparse import coo_array

from simms.similarity import CudaCosineGreedy


@pytest.mark.github_ci
def test_unpacking_sparse_scores_works(pesticides):
    refs, queries = pesticides[:4], pesticides[2:7]
    result = CudaCosineGreedy().sparse_matrix(refs, queries, score_filter=lambda s: s["score"] >= 0.75)
    scores, matches = result.to_coo("score"), result.to_coo("matches")
    assert isinstance(scores, coo_array) and isinstance(matches, coo_array)
    assert scores.shape == (4, 5) and scores.nnz > 0
    np.testing.assert_array_equal(matches.row, scores.row)
    np.testing.assert_array_equal(matches.col, scores.col)
    expected = CosineGreedy().matrix(refs, queries)
    coords = scores.row, scores.col
    assert scores.nnz == np.count_nonzero(expected.to_array("score") >= 0.75)
    np.testing.assert_allclose(scores.data, expected.to_array("score")[coords], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(matches.data, expected.to_array("matches")[coords])
