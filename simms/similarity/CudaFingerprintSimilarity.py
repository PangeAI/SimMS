"""Tiled GPU similarity of matchms molecular fingerprints."""

import json
from itertools import chain

import numpy as np
import torch
from matchms import Fingerprints
from matchms.similarity import FingerprintSimilarity
from scipy import sparse

from ..peaks import PeakArrays
from .vector_similarity_functions import _TiledVectorSimilarity


class CudaFingerprintSimilarity(_TiledVectorSimilarity, FingerprintSimilarity):
    """Compute one score per pair of valid unique compounds in matchms fingerprint order.

    Pass spectra and a chemap generator, existing Fingerprints containers, or
    precomputed 2D arrays with fingerprint_generator=None. Jaccard aliases
    generalized Tanimoto. Dice uses twice the sum of minima divided by the sum
    of both vectors (two empty vectors score zero for Dice and one for Tanimoto).
    """

    def __init__(
        self,
        fingerprint_generator=None,
        similarity_measure="tanimoto",
        set_empty_scores="nan",
        ignore_stereochemistry=False,
        count=False,
        folded=True,
        return_csr=False,
        invalid_policy="raise",
        *,
        batch_size=2048,
        precision="float64",
        **fingerprint_config_kwargs,
    ):
        if similarity_measure not in ("cosine", "tanimoto", "jaccard", "dice"):
            raise ValueError("Unknown similarity measure")
        if isinstance(fingerprint_generator, dict):
            from rdkit.Chem.rdFingerprintGenerator import FingerprintGeneratorFromJSON

            fingerprint_generator = FingerprintGeneratorFromJSON(json.dumps(fingerprint_generator))
        weights = fingerprint_config_kwargs.get("unfolded_weights")
        if weights is not None:
            # JSON object keys are strings. chemap looks up integer feature IDs.
            fingerprint_config_kwargs["unfolded_weights"] = {int(k): float(v) for k, v in weights.items()}
        super().__init__(
            fingerprint_generator,
            "cosine" if similarity_measure == "cosine" else "tanimoto",
            set_empty_scores,
            ignore_stereochemistry,
            count,
            folded,
            return_csr,
            invalid_policy,
            **fingerprint_config_kwargs,
        )
        self.similarity_measure = similarity_measure
        self._configure_tiles(batch_size, precision)

    @property
    def _metric(self):
        return self.similarity_measure

    def to_dict(self):
        parameters = super().to_dict()
        if self.fingerprint_generator is not None:
            if not hasattr(self.fingerprint_generator, "ToJSON"):
                raise TypeError("Serializing a fingerprint generator requires RDKit's ToJSON support")
            parameters["fingerprint_generator"] = json.loads(self.fingerprint_generator.ToJSON())
        config = dict(parameters.pop("fingerprint_config_kwargs"))
        if config.get("folded_weights") is not None:
            config["folded_weights"] = np.asarray(config["folded_weights"]).tolist()
        return {**parameters, **config}

    def _vectors(self, data):
        if isinstance(data, Fingerprints):
            return self._fingerprint_matrix(data)
        if (
            isinstance(data, torch.Tensor)
            or sparse.issparse(data)
            or (isinstance(data, np.ndarray) and data.ndim == 2)
        ):
            if self.fingerprint_generator is not None:
                raise ValueError("Precomputed arrays require fingerprint_generator=None")
            if data.ndim != 2:
                raise ValueError("Expected a 2D fingerprint matrix")
            if isinstance(data, torch.Tensor) and data.layout == torch.sparse_csr:
                data = data.detach().cpu()
                return sparse.csr_matrix(
                    (data.values().numpy(), data.col_indices().numpy(), data.crow_indices().numpy()),
                    shape=tuple(data.shape),
                )
            return data.tocsr() if sparse.issparse(data) else data
        if not hasattr(data, "__len__"):
            data = list(data)
        if len(data) == 0:
            # Empty spectra have no feature width until the other axis is prepared.
            return None
        if isinstance(data, PeakArrays):
            raise ValueError("Generating fingerprints requires spectra with chemical metadata")
        if self.fingerprint_generator is None:
            raise ValueError("Provide a fingerprint_generator for spectra or pass a 2D fingerprint matrix")
        return self._fingerprint_matrix(self._compute_fingerprints_from_spectra(data))

    @staticmethod
    def _unfolded_matrices(left, right):
        # chemap returns feature IDs for binary rows, and (IDs, counts) for count rows.
        # Build a common vocabulary before scoring disjoint compound collections.
        rows = left if left is right else chain(left or (), right or ())
        keys, values, offsets = [], [], [0]
        for row in rows:
            bits, weights = row if isinstance(row, tuple) else (row, np.ones(len(row)))
            keys.append(bits)
            values.append(weights)
            offsets.append(offsets[-1] + len(bits))
        vocabulary, columns = np.unique(np.concatenate(keys), return_inverse=True)
        matrix = sparse.csr_matrix((np.concatenate(values), columns, offsets),
                                   shape=(len(offsets) - 1, len(vocabulary)))
        if left is right:
            return matrix, matrix
        split = len(left) if left is not None else 0
        return matrix[:split], matrix[split:]

    def _inputs(self, spectra_1, spectra_2):
        left = self._vectors(spectra_1)
        right = left if spectra_2 is None or spectra_1 is spectra_2 else self._vectors(spectra_2)
        if isinstance(left, list) or isinstance(right, list):
            if any(side is not None and not isinstance(side, list) for side in (left, right)):
                raise ValueError("Both inputs must use unfolded fingerprints with feature IDs")
            left, right = self._unfolded_matrices(left, right)
        if left is None:
            left = np.empty((0, 0 if right is None else right.shape[1]))
        if right is None:
            right = np.empty((0, left.shape[1]))
        return left, right, spectra_2 is None

    @staticmethod
    def _source(spectra, fingerprints):
        if spectra is not None and fingerprints is not None:
            raise ValueError("Provide either spectra or fingerprints for each input, not both")
        return spectra if fingerprints is None else fingerprints

    def matrix(
        self,
        spectra_1=None,
        spectra_2=None,
        fingerprints_1=None,
        fingerprints_2=None,
        score_fields=None,
        progress_bar=True,
        array_type="scores",
    ):
        left = self._source(spectra_1, fingerprints_1)
        right = self._source(spectra_2, fingerprints_2)
        if left is None:
            raise ValueError("Either spectra_1 or fingerprints_1 must be provided.")
        return super().matrix(left, right, score_fields, progress_bar, array_type)

    def sparse_matrix(
        self,
        spectra_1=None,
        spectra_2=None,
        idx_row=None,
        idx_col=None,
        score_fields=None,
        score_filter=None,
        progress_bar=True,
        *,
        min_score=None,
        fingerprints_1=None,
        fingerprints_2=None,
    ):
        left = self._source(spectra_1, fingerprints_1)
        right = self._source(spectra_2, fingerprints_2)
        if left is None:
            raise ValueError("Either spectra_1 or fingerprints_1 must be provided.")
        return super().sparse_matrix(left, right, idx_row, idx_col, score_fields, score_filter,
                                     progress_bar, min_score=min_score)

    def pair(self, spectrum_1, spectrum_2):
        """Compare two vectors, single-row containers, or two spectra with a generator.

        This extends matchms 1.0.0, whose FingerprintSimilarity.pair raises
        NotImplementedError. Invalid spectra raise the same error as matrix().
        """

        def single(value):
            if isinstance(value, Fingerprints):
                if value.fingerprint_count != 1:
                    raise ValueError("pair expects a single fingerprint per input")
                return value
            if hasattr(value, "peaks"):
                return [value]
            array = value if isinstance(value, torch.Tensor) or sparse.issparse(value) else np.asarray(value)
            if array.ndim == 1:
                return array.reshape(1, -1)
            if array.ndim != 2 or array.shape[0] != 1:
                raise ValueError("pair expects a single fingerprint per input")
            return array

        return self.matrix(
            single(spectrum_1), single(spectrum_2), progress_bar=False, array_type="numpy"
        ).reshape(())
