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

    def _filtered_tiles(self, tiles, symmetric, min_score, min_matches, score_filter=None, diagonal=0):
        """Yield retained upper-triangle or rectangular coordinates and full host records."""
        predicate = score_filter
        if predicate is None and getattr(self.keep_score, "__func__", None) is not BaseSimilarityWithSparse.keep_score:
            predicate = self.keep_score
        structured = self.is_structured_score
        score_dtype = self.score_datatype["score"] if structured else self.score_datatype
        for rs, cs, positions, tile in tiles:
            score = tile[0] if structured else tile
            keep = None
            if min_score is not None:
                # Compare at the precision of the public NumPy score and threshold.
                dtype = np.result_type(score_dtype, min_score)
                keep = score.to(getattr(torch, dtype.name)) >= min_score
            if min_matches is not None:
                enough = tile[1].double() >= min_matches
                keep = enough if keep is None else keep & enough
            if predicate is None and keep is None:
                keep = score != 0
                if structured:
                    keep &= tile[1] != 0

            width = cs.stop - cs.start
            if symmetric and rs == cs and positions is None:
                # Explicit coordinates have already been canonicalized and deduplicated.
                if keep is None:
                    keep = torch.ones_like(score, dtype=torch.bool)
                keep.view(-1, width).triu_(diagonal)

            if keep is None:
                # An arbitrary Python predicate needs every remaining candidate.
                local = np.arange(score.numel()) if positions is None else positions
            else:
                indices = torch.nonzero(keep).flatten()
                if not indices.numel():
                    continue
                tile = tile.index_select(-1, indices)
                local = indices.cpu().numpy()
                if positions is not None:
                    local = positions[local]
            host = tile.cpu().numpy()
            if structured:
                values = np.empty(len(local), dtype=self.score_datatype)
                values["score"], values["matches"] = host
            else:
                values = host
            if predicate is not None:
                keep = np.fromiter(map(predicate, self._predicate_values(values)), bool, count=len(local))
                local, values = local[keep], values[keep]
            if len(local):
                i, j = np.divmod(local, width)
                yield i + rs.start, j + cs.start, values

    _predicate_values = staticmethod(iter)

    def sparse_matrix(
        self, spectra_1, spectra_2=None, idx_row=None, idx_col=None,
        score_fields=None, score_filter=None, progress_bar=True, *, min_score=None, min_matches=None,
    ):
        """Apply inclusive device thresholds before any callable and field projection."""
        fields = self._fields(score_fields)
        left, right, symmetric = self._inputs(spectra_1, spectra_2)
        # SciPy sparse fingerprint matrices expose their number of rows only via shape.
        shape = tuple(data.shape[0] if hasattr(data, "shape") else len(data) for data in (left, right))
        requested = self._coordinate_tiles(idx_row, idx_col, shape, symmetric)
        tiles = self._tiles(left, right, symmetric, requested, progress_bar)
        chunks = []
        for i, j, values in self._filtered_tiles(tiles, symmetric, min_score, min_matches, score_filter):
            chunks.append((i, j, values))
            if symmetric:
                off = i != j
                chunks.append((j[off], i[off], values[off]))
        if chunks:
            rows, cols, values = map(np.concatenate, zip(*chunks))
        else:
            rows = cols = np.empty(0, dtype=np.intp)
            values = np.empty(0, dtype=self.score_datatype)
        return Scores(self._build_sparse_result(rows, cols, values, shape, fields))


class _ScalarCudaSimilarity(CudaSimilarity):
    def sparse_matrix(self, spectra_1, spectra_2=None, idx_row=None, idx_col=None,
                      score_fields=None, score_filter=None, progress_bar=True, *, min_score=None):
        """Apply an inclusive device score threshold before any callable."""
        return super().sparse_matrix(spectra_1, spectra_2, idx_row, idx_col, score_fields,
                                     score_filter, progress_bar, min_score=min_score)
