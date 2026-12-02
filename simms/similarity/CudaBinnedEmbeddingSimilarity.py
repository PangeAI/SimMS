"""GPU-binned, max-normalized spectral embeddings."""

from itertools import islice

import numpy as np
import torch
from matchms.similarity import BinnedEmbeddingSimilarity

from ..peaks import PeakArrays, _spectrum_rows
from .vector_similarity_functions import _TiledVectorSimilarity


class CudaBinnedEmbeddingSimilarity(_TiledVectorSimilarity, BinnedEmbeddingSimilarity):
    """Bin peaks on device, then compare embeddings in batch_size by batch_size tiles."""

    def __init__(
        self,
        similarity="cosine",
        max_mz=1005,
        bin_width=1,
        intensity_power=1,
        *,
        batch_size=2048,
        precision="float64",
    ):
        BinnedEmbeddingSimilarity.__init__(self, similarity, max_mz, bin_width, intensity_power)
        self._configure_tiles(batch_size, precision)

    def _score_tile(self, left, right):
        if self.similarity == "euclidean":
            return super()._score_tile(left, right)

        # sklearn's embedding cosine normalizes each row before GEMM and
        # leaves near-zero rows at their original scale.
        def normalized(data):
            norms = data.norm(dim=1, keepdim=True)
            return data / torch.where(norms < 10 * torch.finfo(data.dtype).eps, 1.0, norms)

        a = normalized(left)
        b = a if left is right else normalized(right)
        return a @ b.T

    @property
    def _metric(self):
        return self.similarity

    def _bin_rows(self, rows):
        output = torch.zeros(
            (len(rows), self.n_bins), device=self.device, dtype=getattr(torch, self.precision)
        )
        # NumPy applies the bin division and intensity power in the input dtype.
        # Group mixed-precision spectra to preserve that rounding at bin edges.
        groups = {}
        for i, (mz, intensities, _) in enumerate(rows):
            groups.setdefault((mz.dtype, intensities.dtype), []).append((i, mz, intensities))
        for group in groups.values():
            mz = torch.as_tensor(np.concatenate([m for _, m, _ in group]), device=self.device)
            intensity = torch.as_tensor(np.concatenate([x for _, _, x in group]), device=self.device)
            indices = np.repeat([i for i, _, _ in group], [len(m) for _, m, _ in group])
            indices = torch.as_tensor(indices, device=self.device)
            valid = (mz >= 0) & (mz <= self.max_mz)
            # A device divisor preserves IEEE division. PyTorch lowers a Python
            # scalar divisor to reciprocal multiplication on CUDA.
            if not mz.is_floating_point():
                mz = mz.to(torch.float64)
            width = mz.new_tensor(self.bin_width)
            bins = (mz[valid] / width).floor().long().clamp_(0, self.n_bins - 1)
            output.view(-1).scatter_add_(
                0,
                indices[valid] * self.n_bins + bins,
                intensity[valid].pow(self.intensity_power).to(output.dtype),
            )
        maxima = output.amax(dim=1, keepdim=True)
        return output / torch.where(maxima > 0, maxima, 1.0)

    def compute_embeddings(self, spectra):
        """Return host embeddings, staging at most batch_size spectra on device."""
        if not hasattr(spectra, "__len__"):
            spectra = list(spectra)
        result = np.empty((len(spectra), self.n_bins), dtype=self.score_datatype)
        iterator = _spectrum_rows(spectra)
        for start in range(0, len(spectra), self.batch_size):
            rows = list(islice(iterator, self.batch_size))
            result[start : start + len(rows)] = self._bin_rows(rows).cpu().numpy()
        return result

    def _inputs(self, spectra_1, spectra_2):
        left = self.compute_embeddings(spectra_1)
        right = left if spectra_2 is None or spectra_1 is spectra_2 else self.compute_embeddings(spectra_2)
        return left, right, spectra_2 is None

    def compute_similarity_matrix_from_embeddings(self, embeddings_1, embeddings_2=None):
        a = self._validate_embeddings(embeddings_1)
        b = a if embeddings_2 is None else self._validate_embeddings(embeddings_2)
        return self._dense_vectors(a, b, embeddings_2 is None, "numpy", False)

    def pair(self, spectrum_1, spectrum_2):
        """Compare two spectra, or two single-row PeakArrays."""
        a = spectrum_1 if isinstance(spectrum_1, PeakArrays) else [spectrum_1]
        b = spectrum_2 if isinstance(spectrum_2, PeakArrays) else [spectrum_2]
        if len(a) != 1 or len(b) != 1:
            raise ValueError("pair expects one spectrum per input")
        return self.matrix(a, b, array_type="numpy", progress_bar=False).reshape(())
