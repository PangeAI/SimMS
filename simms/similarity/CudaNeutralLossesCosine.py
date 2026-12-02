"""CUDA implementation of matchms NeutralLossesCosine."""

import numpy as np

from .CudaCosineGreedy import _GreedySimilarity
from .spectrum_similarity_functions import NEUTRAL_LOSS_ONLY, exact_score


class CudaNeutralLossesCosine(_GreedySimilarity):
    """Greedy cosine using only precursor-shifted matches between fragment peaks."""

    modified = NEUTRAL_LOSS_ONLY

    def _recover(self, left, right, i, j):
        def row(peaks, index):
            n = peaks.lengths[index]
            return np.column_stack((peaks.mz[index, :n], peaks.intensities[index, :n]))

        delta = left.precursor_mz[i] - right.precursor_mz[j]
        return exact_score(
            row(left, i), row(right, j), [delta], self.tolerance, self.mz_power,
            self.intensity_power, raise_zero_division=True,
        )
