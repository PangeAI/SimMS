# Paper Benchmark & Reproduction Kit (`simms-gpu 1.2.0`)

Reproducibility scripts and verified manifests for:

> **SimMS-GPU: Fast Exact Myopic MCES at Ten-Million-Pair Scale**  
> Tornike Onoprishvili (Independent Researcher)  
> ChemRxiv Preprint: https://doi.org/10.26434/chemrxiv.15013521/v1

## Contents

- `panels.py` — Deterministic panel builder (`seed = 4060`) constructing all five panels (`GNPS-Random`, `MSG-Random`, `MSG-Analogs`, `Heavy-NatProd`, `MSG-10M`) from `GNPS-random-10k.mgf` (`simms.utils.download`) and `MassSpecGym` (`roman-bushuiev/MassSpecGym`, revision `018a9542`).
- `worker.py` — SimMS benchmark runner (`CUDA` / `CPU` × `sparse` / `dense`) with NVML telemetry and warm-median timing (`3` trials for `< 30 s`, `1` trial for `>= 30 s`).
- `oracle.py` — Direct upstream `myopic-mces 2.3.0` (`HiGHS` / `CBC`) oracle verifier across 9 subpanels (224,000 pair evaluations, 191,963 distinct pairs).
- `profile_hooks.py` — Stage-by-stage timing & MILP counter instrumentation.
- `validate_results.py` — Integrity and parity validator across hosts, backends, and upstream oracle arrays.
- `make_paper_figures.py` — Generates Figures 1–3 (`figures/fig1_overview.{pdf,png}`, `fig2_speedup_throughput.{pdf,png}`, `fig3_threshold_limits.{pdf,png}`) directly from `manifests/paper_numbers.json`.
- `manifests/` — Pre-built exact molecular axes (`axes.json.gz`), panel statistics (`panels.json`), timing rows (`timing_rows.json`), oracle/backend/cross-host/sparse-dense parity records, validation summary (`validation.json`), and figure input table (`paper_numbers.json`).

## Quick Reproduction

```bash
pip install simms-gpu==1.2.0 myopic-mces==2.3.0 highspy nvidia-ml-py matplotlib

# 1. Verify archived axes checksum & zero-mismatch parity manifests
python benchmarks/paper/validate_results.py

# 2. Run a benchmark panel using the archived exact molecular axes (manifests/axes.json.gz)
python benchmarks/paper/worker.py gnps_random_1m 10 cuda 8 sparse 0

# 3. Run a direct upstream oracle slice (8 CPU threads, HiGHS)
python benchmarks/paper/oracle.py gnps_random_10k 10 HiGHS

# 4. Regenerate all three publication figures directly from verified manifests
python benchmarks/paper/make_paper_figures.py
```

To rebuild `axes.json` from raw source datasets instead of using `manifests/axes.json.gz`:

```bash
python benchmarks/paper/panels.py <path-to-GNPS-random-10k.mgf> <path-to-MassSpecGym.tsv>
```
