from matchms import Scores, calculate_scores
from matchms.similarity import CosineGreedy

from simms.similarity import CudaCosineGreedy
from tests.utils import assert_scores_equal


def test_sparse_calculate_scores(gnps):
    expected = calculate_scores(gnps, gnps, CosineGreedy())
    expected = expected.filter(expected["score"] >= 0.75)
    actual = CudaCosineGreedy(batch_size=128).sparse_matrix(
        gnps, gnps, score_filter=lambda s: s["score"] >= 0.75
    )
    assert_scores_equal(actual, Scores({field: expected.to_coo(field) for field in expected.score_fields}))
