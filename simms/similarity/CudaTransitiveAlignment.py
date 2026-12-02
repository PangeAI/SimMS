# SPDX-License-Identifier: MIT
"""Transitive alignment following Wang et al., JASMS 2024, doi:10.1021/jasms.4c00208."""

from collections import deque
from dataclasses import asdict, dataclass
from itertools import chain, islice, pairwise

import numpy as np
from matchms import Scores
from scipy.sparse import coo_array, issparse

from ..peaks import PeakArrays
from ._transitive_peaks import PeakAligner
from .CudaModifiedCosine import CudaModifiedCosineGreedy


@dataclass(frozen=True)
class AlignmentEdge:
    row: int
    col: int
    score: float
    matches: int
    hops: int


@dataclass
class TransitiveAlignmentResult:
    """Undirected edges occur once (row < col). Paths include every attempted bridge.

    peak_pairs, when requested, contains the final greedy assignment for each
    retained direct or transitive edge, indexed into the *preprocessed* peak rows.
    Pairs are ordered by source peak index.
    """

    n_spectra: int
    direct_edges: list[AlignmentEdge]
    transitive_edges: list[AlignmentEdge]
    paths: dict[tuple[int, int], tuple[int, ...]]
    peak_pairs: dict[tuple[int, int], tuple[tuple[int, int], ...]] | None

    def to_dict(self):
        """Serialize tuple-keyed mappings as records with explicit row/col fields."""
        return {
            "n_spectra": self.n_spectra,
            "direct_edges": [asdict(e) for e in self.direct_edges],
            "transitive_edges": [asdict(e) for e in self.transitive_edges],
            "paths": [{"row": u, "col": v, "path": list(p)} for (u, v), p in self.paths.items()],
            "peak_pairs": None
            if self.peak_pairs is None
            else [
                {"row": u, "col": v, "pairs": [list(pair) for pair in pairs]}
                for (u, v), pairs in self.peak_pairs.items()
            ],
        }

    def to_scores(self, *, sparse=False, transitive_only=False):
        edges = self.transitive_edges if transitive_only else chain(self.direct_edges, self.transitive_edges)
        rows, cols, scores, counts = [], [], [], []
        for e in edges:
            rows.extend((e.row, e.col))
            cols.extend((e.col, e.row))
            scores.extend((e.score, e.score))
            counts.extend((e.matches, e.matches))
        shape = (self.n_spectra, self.n_spectra)
        data = {}
        for name, values, dtype in (("score", scores, np.float64), ("matches", counts, np.intp)):
            coo = coo_array((np.asarray(values, dtype=dtype), (rows, cols)), shape=shape)
            data[name] = coo if sparse else coo.toarray()
        return Scores(data)


def _paths(edges, max_hops):
    # FIFO order finalizes every predecessor's optimal weight before visiting
    # the next layer. Each traversal only touches the source's component.
    neighbors = {}
    for e in edges:
        neighbors.setdefault(e.row, []).append((e.col, e.score))
        neighbors.setdefault(e.col, []).append((e.row, e.score))
    for source in sorted(neighbors):
        depth, weight, parent = {source: 0}, {source: 0.0}, {}
        queue = deque([source])
        while queue:
            u = queue.popleft()
            d = depth[u] + 1
            if max_hops is not None and d > max_hops:
                continue
            for v, score in neighbors[u]:
                total = weight[u] + score
                if v not in depth:
                    depth[v], weight[v], parent[v] = d, total, u
                    queue.append(v)
                elif depth[v] == d and (total > weight[v] or (total == weight[v] and u < parent[v])):
                    weight[v], parent[v] = total, u
        for v, d in depth.items():
            if v > source and d >= 2:
                path = [v]
                while path[-1] != source:
                    path.append(parent[path[-1]])
                yield tuple(reversed(path))


def _batches(items, size):
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


def _precomputed(base, n, min_score, min_matches):
    if isinstance(base, Scores):
        if not {"score", "matches"}.issubset(base.score_fields):
            raise ValueError("base_scores must supply both score and matches")
        field = base.to_coo if base.is_sparse else base.to_array
        scores, counts = field("score"), field("matches")
    else:
        try:
            scores, counts = base["score"], base["matches"]
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("base_scores must supply both score and matches") from exc
    if scores.shape != (n, n) or counts.shape != (n, n):
        raise ValueError("base_scores shape must match the number of spectra on both axes")
    if issparse(scores) != issparse(counts):
        raise ValueError("base score and match fields must both be sparse or both dense")
    if issparse(scores):
        # COO fields can arrive in different orders and have different sparsity.
        # Consider explicitly stored coordinates only, including explicit zeros.
        scores, counts = scores.tocsr(), counts.tocsr()
        s, m = scores.tocoo(), counts.tocoo()
        keys = np.union1d(s.row.astype(np.int64) * n + s.col, m.row.astype(np.int64) * n + m.col)
        if not keys.size:
            return []
        row, col = np.divmod(keys, n)
        sv, mv = np.asarray(scores[row, col]).ravel(), np.asarray(counts[row, col]).ravel()
        keep = (row != col) & (sv >= min_score) & (mv >= min_matches)
        row, col, sv, mv = row[keep], col[keep], sv[keep], mv[keep]
    else:
        row, col = np.nonzero((scores >= min_score) & (counts >= min_matches))
        off = row != col
        row, col = row[off], col[off]
        sv, mv = scores[row, col], counts[row, col]
    edges = {}
    for u, v, score, matches in zip(row, col, sv, mv):
        if not np.isfinite(score) or not np.isfinite(matches) or int(matches) != matches:
            raise ValueError("retained direct edges need finite scores and integer match counts")
        key = tuple(sorted((int(u), int(v))))
        edge = AlignmentEdge(*key, float(score), int(matches), 1)
        previous = edges.get(key)
        if previous is not None and previous != edge:
            # A triangular dense matrix uses zeros for the missing direction.
            if (edge.score, edge.matches) == (0, 0):
                continue
            if (previous.score, previous.matches) != (0, 0):
                raise ValueError(f"inconsistent mirrored base scores for {key}")
        edges[key] = edge
    return [edges[key] for key in sorted(edges)]


class CudaTransitiveAlignment:
    """Build a molecular network on a single collection of spectra.

    Pass base_scores to any entry point to reuse a modified-cosine matrix in
    the same spectrum order and preprocessing. Accepts matchms Scores, a
    structured array, or a mapping of dense or sparse score and matches fields.
    Either triangle or a symmetric matrix is accepted. Self edges are omitted.
    max_hops counts edges. Equal-hop, equal-sum paths prefer the smaller final
    predecessor recursively. On equal peak products, shifted candidates precede
    unshifted candidates, followed by bridge-only candidates (descending source
    index). The direct alignment in row < col orientation is inverted on reverse
    traversal. n_max_peaks and match_limit bound GPU scratch; overflow uses the
    complete preprocessed spectra on the CPU.
    """

    def __init__(
        self,
        tolerance=0.01,
        mz_power=0.0,
        intensity_power=1.0,
        remove_precursor=True,
        offset_to_precursor=-1.6,
        noise_cutoff=0.01,
        min_direct_score=0.7,
        min_direct_matches=6,
        min_transitive_score=0.0,
        max_hops=None,
        batch_size=2048,
        precision="float64",
        *,
        n_max_peaks=None,
        match_limit=2048,
    ):
        self.direct = CudaModifiedCosineGreedy(
            tolerance=tolerance,
            mz_power=mz_power,
            intensity_power=intensity_power,
            remove_precursor=remove_precursor,
            offset_to_precursor=offset_to_precursor,
            noise_cutoff=noise_cutoff,
            batch_size=batch_size,
            precision=precision,
            n_max_peaks=n_max_peaks,
            match_limit=match_limit,
        )
        self.min_direct_score = float(min_direct_score)
        self.min_transitive_score = float(min_transitive_score)
        if not np.all(np.isfinite([self.min_direct_score, self.min_transitive_score])):
            raise ValueError("score thresholds must be finite")
        for name, value in (("min_direct_matches", min_direct_matches), ("max_hops", max_hops)):
            if name == "max_hops" and value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.min_direct_matches = min_direct_matches
        self.max_hops = max_hops

    def _direct_edges(self, peaks, progress_bar):
        # Filter upper-triangle tiles before constructing any per-edge objects.
        edges = []
        if len(peaks) < 2:
            return edges
        for rows, cols, _, tile in self.direct._tiles(peaks, peaks, True, None, progress_bar):
            score, matches = tile.cpu().numpy().reshape(2, rows.stop - rows.start, cols.stop - cols.start)
            keep = (score >= self.min_direct_score) & (matches >= self.min_direct_matches)
            if rows.start == cols.start:
                keep = np.triu(keep, 1)
            for i, j in zip(*np.nonzero(keep)):
                edges.append(
                    AlignmentEdge(
                        int(rows.start + i), int(cols.start + j), float(score[i, j]), int(matches[i, j]), 1
                    )
                )
        return sorted(edges, key=lambda e: (e.row, e.col))

    def align(self, spectra, *, base_scores=None, return_peak_pairs=False, progress_bar=False):
        """Return paths, direct and new edges, and optionally their endpoint peak indices."""
        method = self.direct
        peaks = PeakArrays.from_spectra(
            spectra, True, method.remove_precursor, method.offset_to_precursor, method.noise_cutoff
        )
        direct = (
            self._direct_edges(peaks, progress_bar)
            if base_scores is None
            else _precomputed(base_scores, len(peaks), self.min_direct_score, self.min_direct_matches)
        )
        result = TransitiveAlignmentResult(len(peaks), direct, [], {}, {} if return_peak_pairs else None)
        paths = _paths(direct, self.max_hops)
        first = next(paths, None)
        if first is None and (not direct or not return_peak_pairs):
            return result

        aligner = PeakAligner(peaks, method)
        offsets = {}
        size = 0
        for e in direct:
            for u, v in ((e.row, e.col), (e.col, e.row)):
                offsets[u, v] = size
                size += int(peaks.lengths[u])
        maps = np.full(size, -1, dtype=np.int32)
        for batch in _batches(((e.row, e.col) for e in direct), method.batch_size):
            assignments = aligner.batch(batch, np.zeros(len(batch) + 1, dtype=np.int64), [])
            for (u, v), (_, _, pairs) in zip(batch, assignments):
                for a, b in pairs:
                    maps[offsets[u, v] + a] = b
                    maps[offsets[v, u] + b] = a
                if return_peak_pairs:
                    result.peak_pairs[u, v] = pairs
        if first is None:
            return result
        aligner.set_maps(maps)
        for batch in _batches(chain((first,), paths), method.batch_size):
            endpoints, steps, starts = [], [], [0]
            for path in batch:
                u, v = path[0], path[-1]
                result.paths[u, v] = path
                endpoints.append((u, v))
                steps.extend(offsets[a, b] for a, b in pairwise(path))
                starts.append(len(steps))
            assignments = aligner.batch(endpoints, starts, steps, return_pairs=return_peak_pairs)
            for path, (score, matches, pairs) in zip(batch, assignments):
                if matches and score >= self.min_transitive_score:
                    u, v = path[0], path[-1]
                    result.transitive_edges.append(AlignmentEdge(u, v, score, matches, len(path) - 1))
                    if return_peak_pairs:
                        result.peak_pairs[u, v] = pairs
        return result

    def matrix(self, spectra, *, base_scores=None, transitive_only=False, progress_bar=False):
        """Symmetric dense matchms Scores with a zero diagonal."""
        return self.align(spectra, base_scores=base_scores, progress_bar=progress_bar).to_scores(
            transitive_only=transitive_only
        )

    def sparse_matrix(self, spectra, *, base_scores=None, transitive_only=False, progress_bar=False):
        """Symmetric sparse matchms Scores with one stored entry per direction per edge."""
        return self.align(spectra, base_scores=base_scores, progress_bar=progress_bar).to_scores(
            sparse=True, transitive_only=transitive_only
        )
