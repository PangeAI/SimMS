# Changelog

## v1.1.0

- Added `CudaMyopicMCES` and the cached `MolecularGraphs` container for exact thresholded (`threshold=10.0`) and unrestricted (`threshold=None`) Myopic MCES molecular distances on CUDA with automatic in-process SciPy HiGHS (`scipy.optimize.milp`) fallback and zero new required dependencies.
- Verified `2,240/2,240` exact oracle parity against `myopic-mces 2.3.0` across threshold-10 and unrestricted benchmarks (`92×` faster than 8-core HiGHS and `690×` faster than 8-core CBC on 1,000 mixed pairs; see [benchmarks/myopic_mces_rtx4060.json](benchmarks/myopic_mces_rtx4060.json)).
- Supports `Spectrum` sequences, `SpectraCollection`, one-shot MGF generators, SMILES lists, RDKit `Mol` lists, and prepacked `MolecularGraphs`, with automatic unique-compound deduplication and GPU-side `sparse_matrix(..., max_distance=..., exact_only=...)` filtering.

## v1.0.0

- Install the `simms-gpu` distribution and keep using `import simms`. The release targets Python 3.11 through 3.14 and matchms 1.0. CUDA 12 and 13 extras install the corresponding numba-cuda toolchain. The `fingerprints` extra adds chemap.
- Scorers now return matchms `Scores` from `matrix` and `calculate_scores`. Use the `score` and `matches` fields where available. Sparse scoring filters nonzero pairs and inclusive `min_score` and `min_matches` thresholds on device. Optional Python predicates receive the surviving scores. Spectral scorers accept `SpectraCollection` and `PeakArrays`, with optional device-resident Torch results.
- Added `CudaNeutralLossesCosine`, `CudaEntropyGreedy`, `CudaCosineLinear`, `CudaModifiedCosineLinear` and `CudaBinnedEmbeddingSimilarity`. Updated `CudaCosineGreedy` and `CudaModifiedCosineGreedy` to match the 1.0 greedy algorithms. `CudaModifiedCosine` remains an alias. `CudaFingerprintSimilarity` now accepts matchms fingerprint containers and chemap generators.
- Added `CudaTransitiveAlignment` for molecular networks built from direct modified-cosine edges. It returns transitive edges, paths and optional aligned peak pairs, and accepts precomputed direct scores.
- Fixed greedy score and match-count errors on crowded spectra. Pairs that exceed a GPU peak or candidate limit are rescored with all peaks before filtering. The reported 577-peak self-comparison now returns 1.0 and 577 matches. [Issue #6](https://github.com/PangeAI/SimMS/issues/6)
- Fixed spectrum-array handling. One-dimensional object arrays use the public peak API and invalid numeric arrays get an error identifying the input side. Numeric peak data can be passed as `PeakArrays`. [Issue #9](https://github.com/PangeAI/SimMS/issues/9)
- Thanks to @BioGeek for the Python and CUDA packaging work and for the padded peak-array and device-tensor proposals that inspired this release. [PR #10](https://github.com/PangeAI/SimMS/pull/10), [PR #11](https://github.com/PangeAI/SimMS/pull/11)
