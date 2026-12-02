import numpy as np
from matchms import Scores


def assert_scores_equal(actual, expected, atol=1e-12):
    """Check every score and every integer count, including sparse coordinates."""
    assert isinstance(actual, Scores) and isinstance(expected, Scores)
    assert actual.shape == expected.shape
    assert actual.score_fields == expected.score_fields
    assert actual.is_sparse == expected.is_sparse
    for field in expected.score_fields:
        if expected.is_sparse:
            a, b = actual.to_coo(field), expected.to_coo(field)
            ia, ib = np.lexsort((a.col, a.row)), np.lexsort((b.col, b.row))
            np.testing.assert_array_equal(a.row[ia], b.row[ib])
            np.testing.assert_array_equal(a.col[ia], b.col[ib])
            x, y = a.data[ia], b.data[ib]
        else:
            x, y = actual.to_array(field), expected.to_array(field)
        if field == "matches":
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, atol=atol, rtol=0)
