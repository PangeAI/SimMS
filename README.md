# SimMS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982632.svg)](https://doi.org/10.5281/zenodo.24982632)

SimMS compares tandem mass spectra on an NVIDIA GPU using the scoring algorithms in matchms 1.0.0. A score matrix has one row per reference and one column per query. Peak-matching cosine methods also return the number of assigned peaks.

## Installation

The PyPI distribution is `simms-gpu`. Import it in Python as `simms`. Use Python 3.11 through 3.14. GPU scoring requires an NVIDIA driver and a CUDA-enabled build of PyTorch for the chosen runtime. For CPU molecular scoring, install the base package and select `backend="cpu"`. Choose the matching wheel with the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
# CUDA 12, in an environment with a matching CUDA 12 PyTorch build
pip install "simms-gpu[cu12]"

# CUDA 13
pip install "simms-gpu[cu13]"

# Include chemap for generating molecular fingerprints
pip install "simms-gpu[cu13,fingerprints]"
```

For CUDA 12 fingerprints, use `simms-gpu[cu12,fingerprints]`. The CUDA extras supply the numba-cuda compiler and runtime dependencies. Check PyTorch with `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"` before running on the GPU.

## Quickstart

This example loads the GNPS pesticide library and ranks references for the first query. Both collections use the same m/z grid. One-shot MGF iterators can also be passed directly to `calculate_scores`, `matrix`, `sparse_matrix`, or `PeakArrays.from_spectra`. With `CosineGreedy` defaults, each spectrum needs a positive finite precursor m/z for precursor removal.

```python
import numpy as np
from matchms import Scores, SpectraCollection, calculate_scores
from matchms.importing import load_from_mgf
from simms.similarity import CudaCosineGreedy
from simms.utils import download

spectra = list(load_from_mgf(download("pesticides.mgf")))
refs = SpectraCollection(spectra[:40])
queries = SpectraCollection(spectra[40:])
sim = CudaCosineGreedy()
scores = calculate_scores(spectra_1=refs, spectra_2=queries, similarity_function=sim)
assert isinstance(scores, Scores)

query_scores = scores.to_array("score")[:, 0]
matches = scores.to_array("matches")[:, 0]
for i in np.argsort(-query_scores, kind="stable")[:5]:
    print(i, query_scores[i], matches[i])
```

For an all-against-all comparison use `sim.matrix(refs)`. To reuse padded peak arrays and keep the output on the GPU, use the same scorer directly.

```python
from simms import PeakArrays

left = PeakArrays.from_spectra(refs)
right = PeakArrays.from_spectra(queries)
planes = sim.matrix(left, right, array_type="torch")
best_ref_per_query = planes[0].argmax(dim=0)
```

The default cosine tensor has shape `(2, n_refs, n_queries)`, with score and matches in that order. Scalar methods return a two-dimensional tensor. `batch_size` limits each tile axis. A dense Torch result still needs enough device memory for the entire output.

## GPU similarities

| SimMS class | matchms 1.0.0 counterpart | What it compares |
| --- | --- | --- |
| `CudaCosineGreedy` | `CosineGreedy` | One-to-one fragment matches ranked by weighted intensity product |
| `CudaModifiedCosineGreedy` | `ModifiedCosineGreedy` | Direct and precursor-shifted candidates in a shared assignment |
| `CudaNeutralLossesCosine` | `NeutralLossesCosine` | Precursor-shifted fragment matches |
| `CudaEntropyGreedy` | `EntropyGreedy` | Entropy-weighted fragment, neutral-loss or hybrid matches |
| `CudaCosineLinear` | `CosineLinear` | Linear fragment matching after merging nearby peaks |
| `CudaModifiedCosineLinear` | `ModifiedCosineLinear` | Linear matching with a precursor shift and conflict resolution |
| `CudaBinnedEmbeddingSimilarity` | `BinnedEmbeddingSimilarity` | Cosine or Euclidean similarity of binned intensities |
| `CudaFingerprintSimilarity` | `FingerprintSimilarity` | Tanimoto or cosine over molecular fingerprints |
| `CudaMyopicMCES` | `myopic-mces` (`MCES`) | Exact thresholded or unrestricted Myopic MCES molecular distance (Numba CPU or CUDA, with SciPy HiGHS fallback) |

`CudaModifiedCosine` is an alias for `CudaModifiedCosineGreedy`. Fingerprint matrices are indexed by valid unique compounds, in matchms `Fingerprints.inchikeys` order on each axis. Use a chemap-compatible generator with valid InChIKey and SMILES or InChI metadata, or pass prepared containers as `fingerprints_1` and `fingerprints_2`. A precursor mask for fingerprint scoring must use those same compound axes. A spectrum-level mask is directly reusable when each spectrum represents a different valid compound on its axis. RDKit generators with JSON support can be exported through `to_dict()` and reconstructed from the saved parameters. Embedding, entropy and fingerprint scorers return a single score field.

Binned embeddings and precomputed fingerprints also run on CPU. The six spectral CUDA scorers require a CUDA device or the Numba simulator. For simulator tests, set `NUMBA_ENABLE_CUDASIM=1` before starting Python.

## Myopic MCES (`CudaMyopicMCES`)

`CudaMyopicMCES` computes weighted molecular common-edge distances on CUDA (default) or a multicore CPU. Use `backend="auto"` to select an available device. All three modes accept the same prepared graphs, spectra, SMILES, and RDKit molecules. The package ships one pure-Python wheel. Numba compiles the kernels at runtime.

A finite threshold includes exact hits at the boundary. Use `exact_only=True` for hit retrieval. With the default `always_stronger_bound=True`, dense scores retain upstream's neighborhood bound (`filter2`) when it exceeds the threshold. Other rejections return the threshold with `exact=False`. With `always_stronger_bound=False`, every rejection returns that capped score. Set `threshold=None` for unrestricted exact distances.

```python
from simms import MolecularGraphs
from simms.similarity import CudaMyopicMCES

graphs = MolecularGraphs.from_smiles(["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
mces = CudaMyopicMCES(threshold=10.0)
scores = mces.matrix(graphs)
close_pairs = mces.sparse_matrix(graphs, max_distance=10.0, exact_only=True)
```

Exact-hit queries start with a histogram screen. A Hungarian assignment, local swaps and capped graph search resolve easy pairs. The remaining pairs use a primal-dual relaxation, integer certificates and an oriented-edge HiGHS fallback. `max_frames` defaults to 8,192. Models above `max_gpu_atoms` use CPU refinement. With `backend="cpu"`, Torch output is a CPU tensor.

On one million prepared GNPS pairs at threshold 10, warm exact-hit retrieval took **4.62 s on CUDA** and **11.01 s on CPU**. Both returned all 11,245 reference hits with identical distances. Dense scoring took 7.82 s and 13.22 s, respectively, and matched every reference score and exact flag. These are three-run medians on an RTX 4060 Laptop GPU and eight i9-14900HX P-cores. [Benchmark results](benchmarks/myopic_mces_v1_2_rtx4060.json) · [Benchmark script](benchmarks/benchmark_mces_matrix.py)

## Transitive alignment

`CudaTransitiveAlignment` builds an undirected network from one collection of spectra. Its defaults retain direct modified-cosine edges with a score of at least 0.7 and at least six matches. Each reachable non-edge uses the fewest-hop path with the highest sum of direct scores. Set `max_hops` to limit path length. [Wang et al., JASMS 2024](https://doi.org/10.1021/jasms.4c00208)

```python
from simms.similarity import CudaTransitiveAlignment

aligner = CudaTransitiveAlignment()
result = aligner.align(spectra, return_peak_pairs=True)
bridges = result.to_scores(sparse=True, transitive_only=True)
for edge in result.transitive_edges:
    key = (edge.row, edge.col)
    print(edge.score, result.paths[key], result.peak_pairs[key])
```

The aligner is available by explicit import. `simms.similarity.__all__` lists the pairwise scorers. Use `aligner.sparse_matrix(spectra, min_score=0.8)` to filter the final edges after path selection.

Pass `base_scores=...` to `align`, `matrix`, or `sparse_matrix` to reuse dense or sparse direct scores with both `score` and `matches` fields. Use the same spectrum order and preprocessing as the original calculation. Paths use input spectrum indices. Peak pairs use zero-based indices after precursor and noise filtering. The score matrices store edges symmetrically with a zero diagonal. Use `result.to_dict()` to serialize the paths and evidence to JSON.

## RTX 4060 Laptop benchmark

Each row compares 1,024 references with 1,024 disjoint queries on an Intel Core i9-14900HX and an 8 GB RTX 4060 Laptop GPU. The inputs are the first eligible spectra in file order from GNPS-random-10k, with nonempty peaks and positive finite precursor m/z. The fingerprint rows use two disjoint sets of 1,024 unique compounds from the same file, encoded once with RDKit Morgan radius 2, 2,048 bits and matchms/chemap.

Times are seconds for one warmed dense `matrix` call, using matchms 1.0.0 defaults unless indicated. They include spectrum preparation, device transfers and host output. MGF parsing, fingerprint generation and JIT warmup are excluded. GPU tile size was 256. Flash times include building its CPU index, with the default worker count. Speedup uses the named CPU counterpart. VRAM is peak process memory sampled with NVML every 5 ms, including the CUDA context and allocator caches retained across cases. The JSON also records PyTorch's peak allocated bytes in MiB.

| Method and settings | matchms CPU (s) | SimMS GPU (s) | Speedup | Flash CPU (s) | Max abs. score difference | Count mismatches | VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CosineGreedy | 36.148 | 0.285 | 126.73× | 0.059 | 0 | 0 | 1600 |
| CosineGreedy 0.5 Da | 39.004 | 0.308 | 126.47× | 0.069 | 0 | 0 | 1600 |
| CosineGreedy 0.5 Da mz_power=1.0 | 39.699 | 0.315 | 125.95× | n/a | 0 | 0 | 1600 |
| ModifiedCosineGreedy | 39.709 | 0.286 | 138.75× | n/a | 0 | 0 | 1600 |
| NeutralLossesCosine | 35.542 | 0.278 | 127.92× | n/a | 0 | 0 | 1600 |
| EntropyGreedy fragment | 80.557 | 0.103 | 784.89× | 0.068 | 4.44e-16 | n/a | 1600 |
| EntropyGreedy hybrid | 100.485 | 0.153 | 655.12× | 0.074 | 4.44e-16 | n/a | 1600 |
| CosineLinear | 3.389 | 0.074 | 46.01× | n/a | 0 | 0 | 1600 |
| ModifiedCosineLinear | 4.136 | 0.101 | 40.86× | n/a | 0 | 0 | 1600 |
| BinnedEmbeddingSimilarity float64 | 0.070 | 0.056 | 1.25× | n/a | 2.33e-15 | n/a | 1620 |
| BinnedEmbeddingSimilarity float32 | 0.071 | 0.037 | 1.89× | n/a | 4.61e-07 | n/a | 1620 |
| FingerprintSimilarity tanimoto | 0.042 | 0.048 | 0.88× | n/a | 2.96e-08 | n/a | 1640 |
| FingerprintSimilarity cosine | 0.033 | 0.064 | 0.51× | n/a | 7.38e-08 | n/a | 1640 |

Every cosine peak-matching row agreed on all 1,048,576 scores and counts. Entropy, embedding and fingerprint methods return scores only. Fingerprint CPU computations use float32 inputs, which accounts for small differences against the FP64 GPU calculation.

**Choosing an implementation.** For default fragment cosine or fragment/hybrid entropy on this GNPS slice, the CPU Flash implementations finished first. CosineFlash also led at 0.5 Da. Its interface supports intensity weighting but has no `mz_power` parameter. Use GPU greedy cosine when you need that weighting, or when later operations can consume the device tensor. For repeated searches against a fixed library, matchms can reuse a Flash index. Flash has its own matching conventions, so the parity columns above compare SimMS with the named CPU oracle. For precomputed Morgan fingerprints at this size, the CPU won both comparisons.

**Device-resident output.** With prepacked `PeakArrays`, `CudaCosineGreedy` produced a `(2, 4096, 2048)` FP64 CUDA tensor in 2.044 s, or **4.10 million pairs/s**. The timer excludes initial array construction and includes scoring through CUDA synchronization. Sampled process VRAM peaked at 1,768 MiB, with 137.36 MiB of live PyTorch allocations at their peak.

To reproduce on Linux with a CUDA GPU, run these commands from the checkout. Use `--mgf tests/data/pesticides.mgf --size 32 --demo-rows 48 --demo-cols 24` for a smaller run against the bundled file, with `--output /tmp/pesticides.json` to keep its results separate.

```bash
python -m pip install -e ".[cu13,fingerprints]" nvidia-ml-py
NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0 python benchmarks/benchmark_matchms.py
```

The full-precision results include the dataset SHA-256, software versions, timings and peak memory for each row. [Benchmark script](benchmarks/benchmark_matchms.py) · [Measured results](benchmarks/rtx4060.json)

## Multi-GPU Validation & Scaling

Both GPUs ran the same `simms-gpu 1.0.0` wheel in fresh Python 3.12 environments. The wheel smoke test exercised all nine GPU scorers. All 13 dense matchms comparisons met the [RTX 4060 benchmark](#rtx-4060-laptop-benchmark) parity tolerances, and the 1,024-spectrum transitive alignment matched the CPU reference exactly on both GPUs.

| GPU | Architecture | Wheel extras | PyTorch / CUDA runtime | Pytest | Transitive alignment, warm GPU / CPU (s) |
|---|---|---|---:|---:|---:|
| [NVIDIA GeForce RTX 4090](benchmarks/vast_rtx_4090.json) | Ada Lovelace | `cu12,fingerprints` | 2.10.0 / 12.8 | 341/341 | 0.102 / 17.47 |
| [NVIDIA A100-SXM4-80GB](benchmarks/vast_a100_sxm4.json) | Ampere | `cu13,fingerprints` | 2.15.0 / 13.2 | 341/341 | 0.097 / 32.97 |

Each cell gives **million pairs/s / peak process VRAM (MiB)** for one warmed call with prepacked FP64 `PeakArrays` and tile size 256. Torch returns a dense device tensor. Sparse applies `min_score=0.7` on the GPU and returns the retained coordinates and scores on the host. Throughput counts every evaluated pair. NVML samples process memory every 5 ms, including the CUDA context and allocator caches.

| Scorer | Output | RTX 4090, 4,096 × 2,048 | A100, 4,096 × 2,048 | RTX 4090, 9,000 × 2,048 | A100, 9,000 × 2,048 |
|---|---|---:|---:|---:|---:|
| `CudaCosineGreedy` | Torch | 11.24 / 8,480 | 11.22 / 9,502 | 11.04 / 9,110 | 11.27 / 10,132 |
| `CudaCosineGreedy` | Sparse | 11.08 / 8,544 | 11.11 / 9,566 | 10.40 / 9,252 | 11.02 / 10,274 |
| `CudaModifiedCosineGreedy` | Torch | 10.80 / 8,544 | 10.79 / 9,566 | 10.05 / 9,534 | 10.68 / 10,556 |
| `CudaModifiedCosineGreedy` | Sparse | 10.67 / 8,546 | 10.60 / 9,568 | 9.87 / 9,534 | 10.61 / 10,556 |
| `CudaEntropyGreedy` | Torch | 34.11 / 8,546 | 24.51 / 9,568 | 37.39 / 9,534 | 25.59 / 10,556 |
| `CudaEntropyGreedy` | Sparse | 31.83 / 8,546 | 22.22 / 9,568 | 34.67 / 9,534 | 24.32 / 10,556 |
| `CudaCosineLinear` | Torch | 54.45 / 8,546 | 36.42 / 9,568 | 57.96 / 9,534 | 38.04 / 10,556 |
| `CudaCosineLinear` | Sparse | 47.67 / 8,546 | 31.48 / 9,568 | 50.71 / 9,534 | 33.93 / 10,556 |

GNPS-10k yielded 9,977 eligible spectra in file order. The 8,388,608-pair run used the first 4,096 references and the next 2,048 queries. The 18,432,000-pair run used the first 9,000 references and the last 2,048 queries, including 1,071 spectra present on both sides. Each GPU report includes the dataset and wheel checksums, package versions, exact slices, probe code, timings and memory measurements.

## How do I get reference IDs, query IDs and scores as arrays?

Use `min_score` for an inclusive threshold on the GPU. Cosine scorers also accept `min_matches`. Each selected field is available as a SciPy `coo_array`. Its row and column indices refer to positions in your two input collections.

```python
hits = sim.sparse_matrix(refs, queries, min_score=0.75)
coo = hits.to_coo("score")
ref_idx, query_idx, values = coo.row, coo.col, coo.data
matched_peaks = hits.to_coo("matches").data  # same stored coordinates
```

For a custom rule, pass a Python predicate. When combined with a threshold, it receives only the surviving full scores, before field projection.

```python
hits = sim.sparse_matrix(refs, queries, min_score=0.75, score_filter=lambda s: 3 <= s["matches"] <= 10)
```

Use `idx_row` and `idx_col` to score only a supplied set of coordinate pairs. Repeated coordinates count once. In a commutative self-comparison, either triangle selects the pair and both directions are returned. Thresholding alone still evaluates the pairs before selecting which results to store.

## Citing SimMS

```bibtex
@article{onoprishvili2025simms,
  author  = {Onoprishvili, Tornike and Yuan, Jui-Hung and Petrov, Kamen and Ingalalli, Vijay and Khederlarian, Lila and Leuchtenmuller, Niklas and Chandra, Sona and Duarte, Aurelien and Bender, Andreas and Gloaguen, Yoann},
  title   = {SimMS: A GPU-Accelerated Cosine Similarity implementation for Tandem Mass Spectrometry},
  journal = {Bioinformatics},
  year    = {2025},
  month   = {02},
  doi     = {10.1093/bioinformatics/btaf081}
}

@article{onoprishvili2026mces,
  author  = {Onoprishvili, Tornike},
  title   = {{SimMS-GPU}: Fast Exact Myopic MCES at Ten-Million-Pair Scale},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15013521/v1}
}
```

Full reproducibility scripts, deterministic molecular axes (`seed=4060`), and benchmark manifests for the Myopic MCES paper are available in [`benchmarks/paper/`](benchmarks/paper/) and persistently archived on Zenodo ([`10.5281/zenodo.24982632`](https://doi.org/10.5281/zenodo.24982632)).
