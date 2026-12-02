import numpy as np
import pytest
from matchms.filtering import reduce_to_number_of_peaks
from matchms.similarity import CosineGreedy, ModifiedCosineGreedy

from simms.similarity import CudaCosineGreedy, CudaModifiedCosineGreedy
from tests.utils import assert_scores_equal


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    "oracle,method",
    [
        (CosineGreedy, CudaCosineGreedy),
        (ModifiedCosineGreedy, CudaModifiedCosineGreedy),
    ],
)
@pytest.mark.parametrize("nr,nq", [(64, 128), (16, 32)])
def test_stress(gnps, oracle, method, nr, nq, sparse):
    rows = [reduce_to_number_of_peaks(s, n_max=1024) for s in gnps[: nr + nq]]
    refs, queries = rows[:nr], rows[nr:]
    cpu = oracle(tolerance=0.1)
    gpu = method(tolerance=0.1, batch_size=32, match_limit=1024)
    if sparse:

        def keep(s):
            return s["score"] > 0.1

        actual = gpu.sparse_matrix(refs, queries, score_filter=keep)
        expected = cpu.sparse_matrix(refs, queries, score_filter=keep)
        assert actual.to_coo("score").nnz > 0
        assert_scores_equal(actual, expected)
    else:
        expected = cpu.matrix(refs, queries)
        actual = gpu.matrix(refs, queries, array_type="numpy")
        assert actual.shape == expected.shape == (nr, nq)
        np.testing.assert_allclose(actual["score"], expected.to_array("score"), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual["matches"], expected.to_array("matches"))
