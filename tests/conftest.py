from itertools import islice
from pathlib import Path

import numpy as np
import pytest
from matchms.importing import load_from_mgf

from simms.utils import download


@pytest.fixture(scope="session")
def pesticides():
    return list(load_from_mgf(Path(__file__).parent / "data" / "pesticides.mgf"))


@pytest.fixture(scope="session")
def gnps():
    spectra = load_from_mgf(download("GNPS-random-10k.mgf"))
    eligible = (
        s
        for s in spectra
        if len(s.peaks) and np.isfinite(s.get("precursor_mz") or 0) and (s.get("precursor_mz") or 0) > 0
    )
    return list(islice(eligible, 512))
