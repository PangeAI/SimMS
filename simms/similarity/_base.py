"""matchms score containers and tiled dense / coordinate-restricted sparse output."""

import inspect

import numpy as np
import torch
from matchms import Scores
from matchms.similarity.base_similarity import BaseSimilarityWithSparse


class CudaSimilarity(BaseSimilarityWithSparse):
    score_datatype = np.dtype([("score", np.float64), ("matches", np.int_)])
    score_fields = score_datatype.names

    def to_dict(self):
        params = {}
        for name in inspect.signature(type(self)).parameters:
            value = getattr(self, name)
            params[name] = value.item() if isinstance(value, np.generic) else value
        return {"__Similarity__": type(self).__name__, **params}

    def _fields(self, score_fields):
        if isinstance(score_fields, str):
            score_fields = (score_fields,)
        fields = self._resolve_score_fields(score_fields)
        if len(set(fields)) != len(fields):
            raise ValueError("score_fields must be unique")
        return fields

    def pair(self, spectrum_1, spectrum_2):
        """Return the same zero-dimensional structured array as matchms."""
        return self.matrix([spectrum_1], [spectrum_2], progress_bar=False, array_type="numpy").reshape(())

    def matrix(self, spectra_1, spectra_2=None, score_fields=None, progress_bar=True, array_type="scores"):
        """Return Scores, a structured NumPy array, or a device tensor.

        Torch planes follow score_fields order, by default (score, matches), with
        shape (2, rows, columns) and the requested floating-point precision.
        """
        fields = self._fields(score_fields)
        if array_type not in ("scores", "numpy", "torch"):
            raise ValueError("array_type must be 'scores', 'numpy' or 'torch'")
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        shape = (len(left), len(right))
        if array_type == "torch":
            result = torch.empty(
                (len(fields), *shape), dtype=getattr(torch, self.precision), device=self.device
            )
        elif array_type == "numpy":
            result = np.empty(shape, dtype=[(f, self.score_datatype[f]) for f in fields])
        else:
            result = self._create_dense_result(*shape, fields)

        for rows, cols, _, tile in self._tiles(left, right, symmetric, None, progress_bar):
            if array_type != "torch":
                tile = tile.cpu().numpy()
            for plane, field in enumerate(fields):
                values = tile[self.score_fields.index(field)].reshape(
                    rows.stop - rows.start, cols.stop - cols.start
                )
                dest = result[plane] if array_type == "torch" else result[field]
                dest[rows, cols] = values
                if symmetric and rows.start != cols.start:
                    dest[cols, rows] = values.T
        return Scores(result) if array_type == "scores" else result

    def _coordinate_tiles(self, idx_row, idx_col, shape, symmetric):
        if idx_row is None and idx_col is None:
            return None
        if idx_row is None or idx_col is None:
            raise ValueError("idx_row and idx_col must be given together")
        row, col = np.asarray(idx_row), np.asarray(idx_col)
        if row.ndim != 1 or row.shape != col.shape:
            raise ValueError("idx_row and idx_col must be aligned 1D arrays")
        for index, size in zip((row, col), shape):
            if index.size and index.dtype.kind not in "iu":
                raise TypeError("sparse coordinates must be integers")
            if np.any(index < 0) or np.any(index >= size):
                raise ValueError("sparse coordinate out of bounds")
        tiles = {}
        for i, j in zip(row, col):
            i, j = int(i), int(j)
            if symmetric and i > j:
                i, j = j, i
            r, c = i - i % self.batch_size, j - j % self.batch_size
            width = min(self.batch_size, shape[1] - c)
            tiles.setdefault(r, {}).setdefault(c, []).append((i - r) * width + j - c)
        for columns in tiles.values():
            for c, positions in columns.items():
                columns[c] = list(dict.fromkeys(positions))
        return tiles

    def sparse_matrix(
        self,
        spectra_1,
        spectra_2=None,
        idx_row=None,
        idx_col=None,
        score_fields=None,
        score_filter=None,
        progress_bar=True,
    ):
        """Filter complete, recovered scores before projecting fields into COO arrays."""
        fields = self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        shape = (len(left), len(right))
        requested = self._coordinate_tiles(idx_row, idx_col, shape, symmetric)
        rows, cols, values = [], [], []
        for rs, cs, positions, tile in self._tiles(left, right, symmetric, requested, progress_bar):
            score, matches = tile.cpu().numpy()
            if positions is None:
                positions = np.arange(score.size)
            i, j = np.divmod(positions, cs.stop - cs.start)
            i, j = i + rs.start, j + cs.start
            if symmetric and rs.start == cs.start:
                upper = i <= j
                i, j, score, matches = i[upper], j[upper], score[upper], matches[upper]
            full = np.empty(len(i), dtype=self.score_datatype)
            full["score"], full["matches"] = score, matches
            if score_filter is None and type(self).keep_score is BaseSimilarityWithSparse.keep_score:
                keep = (score != 0) & (matches != 0)
            else:
                predicate = self.keep_score if score_filter is None else score_filter
                keep = np.fromiter((predicate(s) for s in full), dtype=bool, count=len(i))
            if not keep.any():
                continue
            i, j, full = i[keep], j[keep], full[keep]
            rows.append(i)
            cols.append(j)
            values.append(full)
            if symmetric:
                off = i != j
                rows.append(j[off])
                cols.append(i[off])
                values.append(full[off])

        def joined(parts, dtype):
            return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

        return Scores(
            self._build_sparse_result(
                joined(rows, np.intp),
                joined(cols, np.intp),
                joined(values, self.score_datatype),
                shape,
                fields,
            )
        )
