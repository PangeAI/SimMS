# SPDX-License-Identifier: MIT
import json

import numpy as np
import pytest
from matchms import Scores, SpectraCollection, Spectrum
from matchms.similarity import ModifiedCosineGreedy
from scipy.sparse import coo_array

from benchmarks.benchmark_transitive_alignment import assert_parity, cpu_reference
from simms import PeakArrays
from simms.similarity import CudaTransitiveAlignment


def spectrum(mz, intensities, precursor):
    return Spectrum(
        np.array(mz, dtype=float),
        np.array(intensities, dtype=float),
        {"precursor_mz": float(precursor)},
        metadata_harmonization=False,
    )


def chain_spectra(hops):
    # Each modification shifts exactly one of two disjoint fragment groups.
    # Across >=2 hops every fragment therefore has a partial precursor shift.
    mz = np.arange(100, 400, 50)
    precursor = 500
    intensities = [1, 2, 3, 4, 5, 6]
    rows = [spectrum(mz, intensities, precursor)]
    for step, delta in enumerate([1, 3, 7, 13][:hops]):
        mz[step % 2 :: 2] += delta
        precursor += delta
        rows.append(spectrum(mz, intensities, precursor))
    return rows


def base_matrix(n, entries):
    base = np.zeros((n, n), dtype=[("score", float), ("matches", int)])
    for u, v, score, matches in entries:
        base[u, v] = score, matches
    return base


@pytest.mark.github_ci
@pytest.mark.parametrize("hops", [2, 3, 4])
def test_multimodification_chain(hops):
    rows = chain_spectra(hops)
    direct = ModifiedCosineGreedy().pair(rows[0], rows[-1])
    assert (direct["score"], direct["matches"]) == (0.0, 0)
    result = CudaTransitiveAlignment(batch_size=2).align(rows, return_peak_pairs=True)
    assert [(e.row, e.col, e.score, e.matches) for e in result.direct_edges] == [
        (i, i + 1, 1.0, 6) for i in range(hops)
    ]
    assert len(result.transitive_edges) == hops * (hops - 1) // 2
    for e in result.transitive_edges:
        assert (e.score, e.matches, e.hops) == (1.0, 6, e.col - e.row)
        assert result.paths[e.row, e.col] == tuple(range(e.row, e.col + 1))
        assert result.peak_pairs[e.row, e.col] == tuple((i, i) for i in range(6))
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert len(data["paths"]) == len(result.paths)
    assert all(entry["pairs"][0] == [0, 0] for entry in data["peak_pairs"])


@pytest.mark.github_ci
@pytest.mark.parametrize("kind", ["generator", "collection", "arrays"])
def test_supported_inputs_and_transitive_only_scores(kind):
    rows = chain_spectra(2)
    inputs = {
        "generator": lambda: iter(rows),
        "collection": lambda: SpectraCollection(rows),
        "arrays": lambda: PeakArrays.from_spectra(rows),
    }
    method = CudaTransitiveAlignment()
    expected = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    dense = method.matrix(inputs[kind]())
    assert isinstance(dense, Scores) and not dense.is_sparse
    np.testing.assert_array_equal(dense.to_array("score"), expected)
    np.testing.assert_array_equal(dense.to_array("matches"), expected * 6)
    sparse = method.sparse_matrix(inputs[kind](), transitive_only=True)
    assert isinstance(sparse, Scores) and sparse.is_sparse
    for name, value in [("score", 1.0), ("matches", 6)]:
        coo = sparse.to_coo(name)
        assert set(zip(coo.row, coo.col, coo.data)) == {(0, 2, value), (2, 0, value)}
        assert coo.nnz == 2


@pytest.mark.github_ci
def test_sparse_output_threshold_preserves_bridge_paths():
    rows = chain_spectra(2)
    base = base_matrix(3, [(0, 1, 0.75, 6), (1, 2, 0.8, 6)])
    method = CudaTransitiveAlignment()
    scores = method.sparse_matrix(rows, base_scores=base, min_score=1)
    np.testing.assert_array_equal(scores.to_array("score"), [[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    empty = method.sparse_matrix(rows, base_scores=base, min_score=np.nextafter(1.0, np.inf))
    for field, dtype in [("score", np.float64), ("matches", np.intp)]:
        coo = empty.to_coo(field)
        assert isinstance(coo, coo_array) and coo.nnz == 0 and coo.dtype == dtype


@pytest.mark.github_ci
@pytest.mark.parametrize("rows", [[], chain_spectra(0), [spectrum([], [], 500), spectrum([], [], 500)]])
def test_empty_singleton_and_empty_peak_rows(rows):
    result = CudaTransitiveAlignment().align(iter(rows))
    assert result.paths == {} and result.peak_pairs is None
    assert result.direct_edges == result.transitive_edges == []
    assert result.to_scores().shape == (len(rows), len(rows))
    assert result.to_scores(sparse=True).to_coo("score").nnz == 0


@pytest.mark.github_ci
def test_path_weights_hop_limit_and_disconnected_components():
    rows = [chain_spectra(0)[0]] * 8
    # 0 -> 3 -> 2 beats the equally short path via 1. The path to 4 via
    # 5 is shorter than either route via 2, despite lower total weight.
    entries = [
        (0, 1, 0.8, 6),
        (1, 2, 0.9, 6),
        (0, 3, 0.95, 6),
        (3, 2, 1.0, 6),
        (2, 4, 1.0, 6),
        (0, 5, 0.7, 6),
        (5, 4, 0.7, 6),
        (6, 7, 1.0, 6),
        (0, 2, 1.0, 5),
        (0, 7, 0.69, 6),
    ]
    base = base_matrix(8, entries)
    method = CudaTransitiveAlignment()
    result = method.align(rows, base_scores=base)
    assert result.paths[0, 2] == (0, 3, 2)
    assert result.paths[0, 4] == (0, 5, 4)
    assert result.paths[1, 5] == (1, 0, 5)
    assert all(v < 6 for _, v in result.paths)
    assert result.paths[3, 5] == (3, 0, 5)
    limited = CudaTransitiveAlignment(max_hops=2).align(rows, base_scores=base)
    assert limited.paths == {k: v for k, v in result.paths.items() if len(v) <= 3}
    assert CudaTransitiveAlignment(max_hops=1).align(rows, base_scores=base).paths == {}


@pytest.mark.github_ci
def test_precomputed_sparse_independent_coordinates_and_no_direct_rescoring(monkeypatch):
    rows = chain_spectra(2)
    score = coo_array(([0.9, 0.8], ([1, 0], [2, 1])), shape=(3, 3))
    matches = coo_array(([6, 6, 7], ([0, 1, 2], [1, 2, 0])), shape=(3, 3))
    method = CudaTransitiveAlignment()
    monkeypatch.setattr(method, "_direct_edges", lambda *args: pytest.fail("recomputed base scores"))
    expected = method.align(rows, base_scores=Scores({"score": score, "matches": matches}))
    assert expected.paths == {(0, 2): (0, 1, 2)}
    assert [e.score for e in expected.direct_edges] == [0.8, 0.9]
    for dense in (False, True):
        base = {
            k: (a.toarray() if dense else a.T.tocsr()) for k, a in [("score", score), ("matches", matches)]
        }
        assert method.align(rows, base_scores=base) == expected
    with pytest.raises(ValueError, match="shape"):
        method.align(rows, base_scores=base_matrix(2, []))
    with pytest.raises(ValueError, match="matches"):
        method.align(rows, base_scores=Scores({"score": score}))


@pytest.mark.github_ci
def test_no_survivor_despite_direct_endpoint_candidate():
    rows = [spectrum(mz, [1, 1], 100) for mz in ([10, 30], [10, 20], [20, 30])]
    base = base_matrix(3, [(0, 1, 0.5, 1), (1, 2, 0.5, 1)])
    method = CudaTransitiveAlignment(min_direct_score=0.5, min_direct_matches=1)
    result = method.align(rows, base_scores=base, return_peak_pairs=True)
    assert result.paths == {(0, 2): (0, 1, 2)}
    assert (0, 2) not in result.peak_pairs
    assert result.transitive_edges == []
    assert result.to_scores()[0, 2] == {"score": 0.0, "matches": 0}


@pytest.mark.github_ci
@pytest.mark.parametrize("caps", [{}, {"match_limit": 3}, {"n_max_peaks": 2}, {"precision": "float32"}])
@pytest.mark.parametrize("competitor", [1.0, 3.0])
def test_endpoint_pool_conflict_deduplication_full_norms_and_overflow(caps, competitor):
    rows = [
        spectrum([100, 170, 220, 280, 310], [2, 2, 4, 1, 1], 500),
        spectrum([101, 170, 280], [1, 2, 1], 501),
        spectrum([101, 104, 170, 222, 280, 314], [1, competitor, 2, 5, 1, 1], 504),
    ]
    base = base_matrix(3, [(0, 1, 0.8, 3), (1, 2, 0.9, 3)])
    method = CudaTransitiveAlignment(min_direct_matches=3, **caps)
    result = method.align(rows, base_scores=base, return_peak_pairs=True)
    # The endpoint-shifted candidate wins the conflict with the bridge
    # (also on a tie). Two endpoint candidates duplicate composed pairs.
    assert result.peak_pairs[0, 2] == ((0, 1), (1, 2), (3, 4), (4, 5))
    (edge,) = result.transitive_edges
    assert edge.matches == 4
    expected = (2 * competitor + 6) / np.sqrt(26 * (32 + competitor**2))
    assert edge.score == pytest.approx(expected, rel=1e-7 if caps.get("precision") else 1e-15)
    assert (
        not CudaTransitiveAlignment(min_direct_matches=3, min_transitive_score=0.99)
        .align(rows, base_scores=base)
        .transitive_edges
    )


@pytest.mark.github_ci
def test_direct_equal_products_matchms_order_overlapping_windows_and_reverse_maps():
    # Both right peaks qualify unshifted, but only the earlier peak also
    # qualifies shifted. It wins because shifted candidates are visited first.
    rows = [spectrum([100], [1], 501.5), spectrum([99.5, 101], [1, 1], 500)]
    result = CudaTransitiveAlignment(tolerance=1, min_direct_matches=1).align(rows, return_peak_pairs=True)
    assert result.peak_pairs[0, 1] == ((0, 0),)
    order = [0, 2, 1, 3]
    chain = chain_spectra(3)
    result = CudaTransitiveAlignment().align([chain[i] for i in order], return_peak_pairs=True)
    limited = CudaTransitiveAlignment(max_hops=2).align([chain[i] for i in order])
    assert (0, 3) not in limited.paths
    assert len(limited.transitive_edges) == 2
    assert result.paths[0, 3] == (0, 2, 1, 3)
    assert result.peak_pairs[0, 3] == tuple((i, i) for i in range(6))


@pytest.mark.github_ci
def test_filtered_indices_weighted_products_and_full_precision_cap(monkeypatch):
    from simms.similarity import _transitive_peaks

    # All rows lose a low-intensity peak and the precursor. Powers change
    # the products and norms; an unmatched source peak still contributes.
    rows = [
        spectrum([11, 40, 60, 80, 100], [0.001, 2, 3, 1, 1], 100),
        spectrum([11, 41, 60, 101], [0.001, 2, 3, 1], 101),
        spectrum([11, 41, 63, 104], [0.001, 3, 2, 1], 104),
    ]
    setup = {"min_direct_matches": 2, "min_direct_score": 0.0, "mz_power": 1.0, "intensity_power": 0.5}
    base = base_matrix(3, [(0, 1, 0.8, 2), (1, 2, 0.8, 2)])
    recover = _transitive_peaks._recover
    calls = []

    def track(peaks, method, u, v, *rest):
        calls.append((u, v))
        return recover(peaks, method, u, v, *rest)

    monkeypatch.setattr(_transitive_peaks, "_recover", track)
    left = np.array([40, 60, 80]) * np.sqrt([2, 3, 1])
    right = np.array([41, 63]) * np.sqrt([3, 2])
    expected = left[:2] @ right / (np.linalg.norm(left) * np.linalg.norm(right))
    for caps in ({}, {"match_limit": 1, "precision": "float32"}):
        result = CudaTransitiveAlignment(**setup, **caps).align(
            rows, base_scores=base, return_peak_pairs=True
        )
        assert result.peak_pairs[0, 2] == ((0, 0), (1, 1))
        (edge,) = result.transitive_edges
        assert (edge.score, edge.matches) == (pytest.approx(expected, abs=2e-15, rel=0), 2)
        assert calls == ([(0, 1), (1, 2), (0, 2)] if caps else [])


def test_pesticides_exact_cpu_parity(pesticides):
    # Exercise the real-file network as well as the handcrafted fixtures.
    params = {"min_direct_score": 0.5, "min_direct_matches": 3}
    expected = cpu_reference(pesticides, **params)
    actual = CudaTransitiveAlignment(**params).align(pesticides, return_peak_pairs=True)
    assert expected.direct_edges and expected.transitive_edges
    assert_parity(expected, actual)
