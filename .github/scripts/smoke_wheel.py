"""Run outside the checkout with a wheel installed into a fresh environment."""

import sys
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from matchms import Spectrum, similarity
from numba import cuda
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

import simms
from simms import similarity as gpu


def main(version):
    dist = distribution("simms-gpu")
    assert Path(simms.__file__).resolve() == dist.locate_file("simms/__init__.py").resolve()
    assert Path(simms.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert simms.__version__ == dist.version == version
    spectrum = Spectrum(
        np.array([50.0, 75.0]),
        np.array([2.0, 8.0]),
        {"precursor_mz": 100.0, "smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"},
        metadata_harmonization=False,
    )
    for name in (
        "CosineGreedy",
        "ModifiedCosineGreedy",
        "NeutralLossesCosine",
        "EntropyGreedy",
        "CosineLinear",
        "ModifiedCosineLinear",
        "BinnedEmbeddingSimilarity",
        "FingerprintSimilarity",
    ):
        kwargs = (
            {"fingerprint_generator": GetMorganGenerator(radius=2, fpSize=128)}
            if name == "FingerprintSimilarity"
            else {}
        )
        expected = getattr(similarity, name)(**kwargs).matrix([spectrum], progress_bar=False)
        actual = getattr(gpu, "Cuda" + name)(**kwargs).matrix(
            [spectrum], array_type="torch", progress_bar=False
        )
        assert actual.is_cuda == (not cuda.config.ENABLE_CUDASIM)
        planes = actual.cpu().numpy().reshape(-1)
        np.testing.assert_allclose(planes[0], expected.to_array("score").item(), atol=1e-12, rtol=0)
        assert planes[0] > 0
        if "matches" in expected.score_fields:
            assert planes[1] == expected.to_array("matches").item() == 2
        print(f"Cuda{name}: {planes.tolist()} ({actual.device})")
    molecules = simms.MolecularGraphs.from_smiles(["CC", "NN"])
    distances = gpu.CudaMyopicMCES(threshold=2).matrix(molecules, progress_bar=False)
    np.testing.assert_array_equal(distances.to_array("score"), [[0, 2], [2, 0]])
    assert distances.to_array("exact").all()
    forced = gpu.CudaMyopicMCES(max_frames=1).pair("C1CCCCC1", "C1CC1.C1CC1")
    assert forced.item() == (4, True)
    print("CudaMyopicMCES: exact GPU and HiGHS fallback distances")
    network = gpu.CudaTransitiveAlignment(min_direct_matches=2).sparse_matrix([spectrum, spectrum])
    matches = network.to_coo("matches")
    assert sorted(zip(matches.row, matches.col, matches.data)) == [(0, 1, 2), (1, 0, 2)]
    np.testing.assert_allclose(network.to_coo("score").data, [1.0, 1.0], atol=1e-12, rtol=0)
    print("CudaTransitiveAlignment: one symmetric direct edge")
    print(f"simms-gpu {version} from {simms.__file__}")


if __name__ == "__main__":
    main(sys.argv[1])
