import pytest
from matchms import calculate_scores
from matchms import similarity as cpu
from matchms.filtering import derive_inchikey_from_inchi
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from simms import similarity as gpu
from tests.utils import assert_scores_equal


@pytest.mark.github_ci
@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("CosineGreedy", {}),
        ("ModifiedCosineGreedy", {}),
        ("NeutralLossesCosine", {}),
        ("EntropyGreedy", {"matching_mode": "fragment"}),
        ("EntropyGreedy", {"matching_mode": "hybrid"}),
        ("CosineLinear", {}),
        ("ModifiedCosineLinear", {}),
        ("BinnedEmbeddingSimilarity", {}),
        ("FingerprintSimilarity", {"similarity_measure": "tanimoto"}),
        ("FingerprintSimilarity", {"similarity_measure": "cosine"}),
    ],
)
def test_calculate_scores_compatibility(pesticides, method, kwargs):
    refs, queries = pesticides[:3], pesticides[2:6]
    atol = 1e-12 if method in {"BinnedEmbeddingSimilarity", "EntropyGreedy"} else 0.0
    if method == "FingerprintSimilarity":
        pytest.importorskip("chemap")
        refs, queries = ([derive_inchikey_from_inchi(s) for s in side] for side in (refs, queries))
        kwargs = dict(kwargs, fingerprint_generator=GetMorganGenerator(radius=2, fpSize=2048))
        # matchms computes fingerprint similarities on float32 inputs.
        atol = 2e-7
    expected = calculate_scores(refs, queries, getattr(cpu, method)(**kwargs))
    actual = calculate_scores(refs, queries, getattr(gpu, "Cuda" + method)(**kwargs, batch_size=2))
    assert_scores_equal(actual, expected, atol=atol)
    assert actual.to_array("score").max() > 0
