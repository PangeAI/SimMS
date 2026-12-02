import numpy as np
from matchms import Spectrum


def _peak_array(values):
    array = np.asarray(values)
    return array.copy() if array.dtype.kind == "f" else array.astype(float)


class SpectrumBuilder:
    """Builder class to better handle Spectrum creation throughout all matchms unit tests."""

    def __init__(self):
        self._mz = np.array([], dtype="float")
        self._intensities = np.array([], dtype="float")
        self._metadata = {}
        self._metadata_harmonization = False

    def from_spectrum(self, spectrum: Spectrum):
        return (
            self.with_mz(spectrum.peaks.mz)
            .with_intensities(spectrum.peaks.intensities)
            .with_metadata(spectrum.metadata)
        )

    def with_mz(self, mz: np.ndarray):
        self._mz = _peak_array(mz)
        return self

    def with_intensities(self, intensities: np.ndarray):
        self._intensities = _peak_array(intensities)
        return self

    def with_metadata(self, metadata: dict, metadata_harmonization: bool = False):
        self._metadata = metadata.copy()
        self._metadata_harmonization = metadata_harmonization
        return self

    def build(self) -> Spectrum:
        return Spectrum(
            mz=self._mz,
            intensities=self._intensities,
            metadata=self._metadata,
            metadata_harmonization=self._metadata_harmonization,
        )


def spectra_factory(key, values):
    builder = SpectrumBuilder()
    spectra = [builder.with_metadata({key: x}).build() for x in values]
    return spectra
