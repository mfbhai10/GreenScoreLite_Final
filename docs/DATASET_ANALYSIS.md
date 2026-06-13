# Dataset Analysis: Python Under the Microscope (`archive.zip`)

**Source:** `data/raw/archive.zip`  
**Dataset name:** Python Energy Microscope Dataset  
**Analysis date:** 2026-06-13  
**Purpose:** Complete inventory before ML development (Phase 1)

---

## Executive Summary

The archive contains benchmark measurements for **15 algorithms** × **5 Python execution methods**, with **50 repeated runs** per algorithm–method pair for energy and time. Carbon footprint is **derived from energy**, not measured directly. GreenScore is a **weighted composite of per-algorithm normalized metrics**.

| Dimension | Count |
|-----------|-------|
| Top-level folders | 7 data folders + metadata |
| CSV files | **170** |
| Raw run-level rows (joinable energy + time) | **3,750** (75 combos × 50 runs) |
| Aggregated algorithm–method rows | **75** (15 × 5) |
| Execution methods | 5 |
| Benchmark algorithms | 15 |

**Pipeline mapping (high level):**

| Pipeline | Role | Primary raw inputs |
|----------|------|-------------------|
| **Pipeline 1** | Predict Energy, Time, Carbon from Algorithm + Method | 150 raw benchmark CSVs under `{method}/energy/` and `{method}/time/` |
| **Pipeline 2** | Predict GreenScore from Energy, Time, Carbon | `aggregate/*.csv` (or averages built from raw data) + GreenScore labels from `analysis/` |

---

## Archive Contents Overview

```
archive.zip (177 files, ~539 KB uncompressed)
├── aggregate/          # Cross-method averages (3 CSVs)
├── analysis/           # Normalized scores & GreenScore (7 CSVs)
├── cpython/            # Raw + per-method averages for CPython
├── ctypes/             # Raw + per-method averages for ctypes
├── cython/             # Raw + per-method averages for Cython
├── pycompile/          # Raw + per-method averages for py_compile
├── pypy/               # Raw + per-method averages for PyPy
├── inputs/             # Benchmark configuration scripts (non-tabular)
├── system_info.json    # Hardware / software environment
├── README.md           # Upstream dataset documentation
├── LICENSE             # MIT License
└── .gitignore
```

---

## 1. Folder Descriptions

### `aggregate/`

Pre-computed **cross-method summary tables**. Each file is a wide-format matrix: rows = algorithms, columns = execution methods. Values are **means across the 50 runs** (with two exceptions noted under Data Quality).

These files are the fastest path to the **75-row aggregated dataset** used for Pipeline 2 and for validating Pipeline 1 outputs.

| File | Metric | Unit |
|------|--------|------|
| `energy_com.csv` | Average CPU package energy | μJ (microjoules) |
| `time_com.csv` | Average execution time | seconds |
| `carbon_footprint.csv` | Derived carbon emissions | gCO₂eq |

### `analysis/`

**Downstream analytical products** derived from `aggregate/` data. Includes min–max normalization, method-level statistics, and final GreenScore rankings. These files are essential for **verifying** the GreenScore implementation (Phase 3) and for providing **ground-truth labels** for Pipeline 2. They should **not** be used as training inputs for Pipeline 1 (that would leak target information through pre-aggregated structure).

| File | Purpose |
|------|---------|
| `energy_nom_score.csv` | Per-algorithm, per-method normalized energy (0–1) |
| `time_nom_score.csv` | Per-algorithm, per-method normalized time (0–1) |
| `carbon_nom_score.csv` | Per-algorithm, per-method normalized carbon (0–1) |
| `energy_vs_carbon_vs_time.csv` | Method-level raw metric means (5 rows) |
| `green_score_components_means.csv` | Method-level mean of normalized components |
| `green_score_ranking.csv` | Method-level final GreenScore and rank |
| `std_summary.csv` | Method-level standard deviations |

### `cpython/`, `ctypes/`, `cython/`, `pycompile/`, `pypy/`

One folder per **execution method**. Each follows the same internal layout:

```
{method}/
├── energy/
│   ├── {algorithm}_{method}.csv   # 15 files — raw energy per run
│   └── energy_avg.csv             # Per-algorithm mean energy for this method
└── time/
    ├── {algorithm}_{method}.csv   # 15 files — raw time per run
    └── time_avg.csv               # Per-algorithm mean time for this method
```

| Method folder | Description |
|---------------|-------------|
| `cpython/` | Standard CPython 3.13.2 interpreter |
| `ctypes/` | Python with C types / native bindings |
| `cython/` | Cython-compiled extensions (Cython 3.0.12) |
| `pycompile/` | Pre-compiled Python bytecode (`py_compile`) |
| `pypy/` | PyPy 7.3.19 JIT interpreter |

**Total per method folder:** 32 files (30 raw benchmark CSVs + 2 average summaries).

### `inputs/`

Non-tabular **benchmark configuration** used when running the original experiments. Not required for ML training, but useful for understanding benchmark parameters.

| File | Description |
|------|-------------|
| `input.py` | Python dict of per-benchmark parameters (`test_n`, matrix sizes, DNA length, etc.) — all benchmarks use `test_n: 50` |
| `dna.txt` | DNA sequence input for sequence benchmarks |
| `input_fasta.txt` | FASTA-format input for the `fasta` benchmark |

### Root metadata files

| File | Description |
|------|-------------|
| `system_info.json` | Test machine specs: Linux x86_64, 7.44 GB RAM, Python/PyPy/Cython versions, pyRAPL 0.2.3.1, peripherals disabled for controlled measurement |
| `README.md` | Upstream dataset documentation and citation |
| `LICENSE` | MIT License |

---

## 2. Benchmark Algorithms (15)

Canonical algorithm names (from `aggregate/energy_com.csv`):

| # | Algorithm | Typical workload |
|---|-----------|------------------|
| 1 | `K_Nucleotide` | Nucleotide counting |
| 2 | `binary_trees` | Binary tree allocation |
| 3 | `fannkuch_redux` | Permutation generation |
| 4 | `fasta` | FASTA gene sequence processing |
| 5 | `hanoi` | Tower of Hanoi |
| 6 | `knn` | K-nearest neighbors |
| 7 | `mandelbrot` | Mandelbrot set computation |
| 8 | `n_queens` | N-Queens problem |
| 9 | `nbody` | N-body simulation |
| 10 | `pi_digits` | Pi digit extraction |
| 11 | `regex_redux` | Regular expression reduction |
| 12 | `reverse_complement` | DNA reverse complement |
| 13 | `sieve` | Prime sieve |
| 14 | `spectral_norm` | Spectral norm of a matrix |
| 15 | `strassen` | Strassen matrix multiplication |

---

## 3. Execution Methods (5)

| Method | Column name in aggregate files | Folder |
|--------|-------------------------------|--------|
| CPython | `cpython` | `cpython/` |
| ctypes | `ctypes` | `ctypes/` |
| Cython | `cython` | `cython/` |
| py_compile | `pycompile` | `pycompile/` |
| PyPy | `pypy` | `pypy/` |

---

## 4. CSV File Inventory

### 4.1 Summary by category

| Category | Count | Row granularity | Used by |
|----------|-------|-----------------|---------|
| Raw energy benchmarks | 75 | 50 runs each (2 exceptions: 150) | Pipeline 1 |
| Raw time benchmarks | 75 | 50 runs each | Pipeline 1 |
| Method energy averages | 5 | 15 algorithms each | Validation |
| Method time averages | 5 | 15 algorithms each | Validation |
| Aggregate cross-method | 3 | 15 algorithms × 5 methods (wide) | Pipeline 2, validation |
| Analysis / derived | 7 | 5 or 15 rows | GreenScore verification, Pipeline 2 labels |
| **Total** | **170** | | |

### 4.2 Aggregate files (3)

#### `aggregate/energy_com.csv`

| Property | Value |
|----------|-------|
| Rows | 15 |
| Columns | `algorithm`, `cpython`, `ctypes`, `cython`, `pycompile`, `pypy` |
| Units | μJ (average package energy) |
| Description | Mean energy per algorithm per execution method |

#### `aggregate/time_com.csv`

| Property | Value |
|----------|-------|
| Rows | 15 |
| Columns | `algorithm`, `cpython`, `ctypes`, `cython`, `pycompile`, `pypy` |
| Units | seconds |
| Description | Mean execution time per algorithm per execution method |

#### `aggregate/carbon_footprint.csv`

| Property | Value |
|----------|-------|
| Rows | 15 |
| Columns | `algorithm`, `cpython_CO2e_g`, `ctypes_CO2e_g`, `cython_CO2e_g`, `pycompile_CO2e_g`, `pypy_CO2e_g` |
| Units | gCO₂eq |
| Description | Carbon footprint derived from energy (see §6) |

### 4.3 Analysis files (7)

#### `analysis/energy_nom_score.csv`

| Property | Value |
|----------|-------|
| Rows | 15 |
| Columns | `algorithm`, `cpython`, `ctypes`, `cython`, `pycompile`, `pypy` |
| Range | 0.0 – 1.0 |
| Description | Min–max normalized energy **per algorithm** across the 5 methods |

#### `analysis/time_nom_score.csv`

Same structure as `energy_nom_score.csv`, for execution time.

#### `analysis/carbon_nom_score.csv`

| Property | Value |
|----------|-------|
| Rows | 15 |
| Columns | `algorithm`, `{method}_CO2e_g` for each method |
| Description | Min–max normalized carbon **per algorithm** across the 5 methods |

#### `analysis/energy_vs_carbon_vs_time.csv`

| Property | Value |
|----------|-------|
| Rows | 5 (one per method) |
| Columns | `method`, `energy_mean_μJ`, `time_mean_s`, `carbon_mean_gCO2eq` |
| Description | Method-level averages of raw (non-normalized) metrics |

#### `analysis/green_score_components_means.csv`

| Property | Value |
|----------|-------|
| Rows | 5 |
| Columns | `method`, `energy_mean`, `time_mean`, `carbon_mean` |
| Description | Method-level mean of per-algorithm normalized scores |

#### `analysis/green_score_ranking.csv`

| Property | Value |
|----------|-------|
| Rows | 5 |
| Columns | `method`, `energy_mean`, `time_mean`, `carbon_mean`, `green_score` |
| Description | Final method-level GreenScore (lower = more sustainable) |

**Verified ranking (best to worst):** ctypes → pypy → cython → pycompile → cpython

#### `analysis/std_summary.csv`

| Property | Value |
|----------|-------|
| Rows | 5 |
| Columns | `method`, `energy_std_μJ`, `time_std_s`, `carbon_std_gCO2eq` |
| Description | Standard deviation of raw metrics across the 15 benchmarks per method |

### 4.4 Raw benchmark files (150)

**Naming pattern:** `{method}/{metric}/{algorithm}_{method}.csv`

**Energy file schema (50 rows each):**

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | ISO datetime | Measurement timestamp |
| `function` | string | Always `run_energy_benchmark` |
| `run` | integer | Run number (1–50) |
| `package (uJ)` | float | CPU package energy (Intel RAPL via pyRAPL) |
| `dram (uJ)` | float | DRAM energy — **always 0** in this dataset |

**Time file schema (50 rows each):**

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | ISO datetime | Measurement timestamp |
| `function` | string | Always `run_time_benchmark` |
| `run` | integer | Run number (1–50) |
| `execution_time (s)` | float | Wall-clock execution time |

**Complete raw file listing (150 files):**

For each method in `[cpython, ctypes, cython, pycompile, pypy]` and each algorithm in the canonical list above, there is exactly one energy file and one time file:

```
{method}/energy/{algorithm}_{method}.csv
{method}/time/{algorithm}_{method}.csv
```

**Exceptions / naming anomalies (4 files):**

Some files in `cython/` and `pypy/` use `_cpython` in the filename instead of the expected method suffix. The data still maps to the correct algorithm and matches aggregate values.

| File | Issue |
|------|-------|
| `cython/energy/reverse_complement_cpython.csv` | Filename says `cpython`, folder is `cython` |
| `cython/energy/spectral_norm_cpython.csv` | Filename says `cpython`, folder is `cython` |
| `cython/time/spectral_norm_cpython.csv` | Filename says `cpython`, folder is `cython` |
| `pypy/time/spectral_norm_cpython.csv` | Filename says `cpython`, folder is `pypy` |

### 4.5 Method average files (10)

#### `{method}/energy_avg.csv` (×5)

| Column | Description |
|--------|-------------|
| `filename` | Benchmark stem (e.g. `binary_trees_cpython`) |
| `average_package (uJ)` | Mean of 50 runs (or 150 for ctypes knn/strassen) |

Verified: values match `aggregate/energy_com.csv` exactly for all 5 methods.

#### `{method}/time_avg.csv` (×5)

| Column | Description |
|--------|-------------|
| `filename` | Benchmark stem |
| `average_execution_time (s)` | Mean execution time |

Verified: values match `aggregate/time_com.csv`.

---

## 5. Relationships Between Files

### 5.1 Data flow diagram

```mermaid
flowchart TD
    subgraph raw [Raw Measurements]
        E["{method}/energy/{algo}_{method}.csv<br/>50 runs × package uJ"]
        T["{method}/time/{algo}_{method}.csv<br/>50 runs × time s"]
    end

    subgraph per_method [Per-Method Summaries]
        EA["{method}/energy_avg.csv"]
        TA["{method}/time_avg.csv"]
    end

    subgraph agg [Cross-Method Aggregates]
        EC["aggregate/energy_com.csv"]
        TC["aggregate/time_com.csv"]
        CF["aggregate/carbon_footprint.csv"]
    end

    subgraph analysis [Analysis Layer]
        EN["analysis/energy_nom_score.csv"]
        TN["analysis/time_nom_score.csv"]
        CN["analysis/carbon_nom_score.csv"]
        GS["analysis/green_score_ranking.csv"]
    end

    E --> EA --> EC
    T --> TA --> TC
    EC --> CF
    EC --> EN
    TC --> TN
    CF --> CN
    EN --> GS
    TN --> GS
    CN --> GS
```

### 5.2 Join keys

| Relationship | Join key | Notes |
|--------------|----------|-------|
| Energy ↔ Time (run-level) | `method` + `algorithm` + `run` | Pair files by matching run number; yields 3,750 rows |
| Raw → `energy_avg` / `time_avg` | `method` + `algorithm` | Average of all runs in raw file |
| `energy_avg` → `aggregate/energy_com` | `algorithm` + `method` | Wide pivot; values verified identical |
| `aggregate/energy_com` → `carbon_footprint` | `algorithm` + `method` | Carbon = energy × conversion factor |
| Aggregate → `analysis/*_nom_score` | `algorithm` + `method` | Min–max normalization per algorithm |
| Normalized scores → GreenScore | `method` | Weighted mean across 15 algorithms |

### 5.3 Derived datasets for GreenScoreLite

#### Master dataset (`data/processed/master_dataset.csv` — Phase 2)

Built by joining raw energy and time files on `run`, then deriving carbon per row.

| Column | Source |
|--------|--------|
| `algorithm` | Parsed from filename |
| `method` | Parsed from folder name |
| `run` | `run` column in raw CSVs |
| `energy` | `package (uJ)` from energy CSV |
| `time` | `execution_time (s)` from time CSV |
| `carbon` | Derived: `(energy_μJ / 1,000,000) × 0.000475` gCO₂eq |

**Expected size:** 3,750 rows (75 algorithm–method pairs × 50 runs)

#### Aggregated dataset (`data/processed/aggregated_dataset.csv` — Phase 4)

Built by melting aggregate files or averaging the master dataset.

| Column | Source |
|--------|--------|
| `algorithm` | `aggregate/*.csv` row index |
| `method` | Column name (melted from wide format) |
| `energy` | `aggregate/energy_com.csv` |
| `time` | `aggregate/time_com.csv` |
| `carbon` | `aggregate/carbon_footprint.csv` |
| `greenscore` | Computed via normalization + formula (§6) |

**Expected size:** 75 rows

---

## 6. GreenScore Methodology (from dataset)

### 6.1 Carbon conversion

```
carbon (gCO₂eq) = energy (J) × 0.000475
                = (energy_μJ / 1,000,000) × 0.000475
```

Verified against `aggregate/carbon_footprint.csv` with negligible floating-point difference.

### 6.2 Normalization

For each **algorithm independently**, raw metric values are min–max scaled across the **5 execution methods**:

```
normalized = (value - min_across_methods) / (max_across_methods - min_across_methods)
```

Lower raw values → lower normalized scores → better sustainability. Confirmed on `K_Nucleotide` energy values.

### 6.3 GreenScore formula

**Per algorithm–method pair:**

```
GreenScore = 0.4 × norm_energy + 0.4 × norm_carbon + 0.2 × norm_time
```

**Method-level GreenScore** (as in `analysis/green_score_ranking.csv`):

```
GreenScore_method = mean over 15 algorithms of per-algorithm GreenScore
```

Verified: recomputed method-level scores match `green_score_ranking.csv` to machine precision.

---

## 7. Data Quality Assessment

### 7.1 Missing values

| Scope | Result |
|-------|--------|
| Raw energy files (3,950 energy rows total) | **No empty or null cells** |
| Raw time files (3,750 time rows) | **No empty or null cells** |
| Aggregate & analysis files | **Complete** — no missing entries |

### 7.2 Duplicate values

| Check | Result |
|-------|--------|
| Duplicate `run` numbers within standard 50-run files | **None** — runs 1–50 appear exactly once |
| `ctypes/energy/knn_ctypes.csv` | 150 rows with **duplicate run IDs** (each run 1–50 appears twice; runs 51–100 also present) — see below |
| `ctypes/energy/strassen_ctypes.csv` | Same 150-row pattern as knn |

### 7.3 Notable anomalies

| Issue | Impact | Recommended handling |
|-------|--------|---------------------|
| `knn_ctypes` and `strassen_ctypes` energy files have **150 rows** vs 50 in matching time files | Aggregate uses mean of all 150 energy readings; master dataset join uses `min(energy_rows, time_rows)` = **50 rows** | For Pipeline 1 training, use first 50 runs or average energy to 50 values before joining; document choice |
| 4 files with `_cpython` suffix in non-cpython folders | Cosmetic naming only; values match aggregates | Map by folder (`method`) + algorithm stem, not filename suffix |
| `dram (uJ)` always 0 | DRAM energy not captured on this hardware | Use `package (uJ)` only |
| `cython/energy_avg.csv` lists 2 entries as `*_cpython` | Copy artifact from CPython runs reused in Cython context | Use `aggregate/` as canonical source for averages |

### 7.4 Measurement environment

From `system_info.json`:

- **OS:** Linux 6.8.0-59-generic, x86_64
- **RAM:** 7.44 GB
- **Energy tool:** pyRAPL 0.2.3.1 (Intel RAPL)
- **Controlled conditions:** WiFi, GPU, Bluetooth, microphone, camera disabled; on AC power; brightness 100%

---

## 8. Pipeline 1: Benchmark Imputation — File Selection

**Goal:** Predict `energy`, `time`, `carbon` from `algorithm` + `method`.

### 8.1 Primary training files (required)

| Files | Count | Role |
|-------|-------|------|
| `{method}/energy/{algorithm}_{method}.csv` | 75 | Target feature: energy per run |
| `{method}/time/{algorithm}_{method}.csv` | 75 | Target feature: time per run |

Carbon is **not stored at run level** — derive from energy using the conversion factor in §6.1.

**Constructed training set:** 3,750 rows with features `(algorithm, method)` and targets `(energy, time, carbon)`.

### 8.2 Supporting / validation files (recommended)

| File | Purpose |
|------|---------|
| `aggregate/energy_com.csv` | Validate run-level averages after aggregation |
| `aggregate/time_com.csv` | Validate time averages |
| `aggregate/carbon_footprint.csv` | Validate carbon derivation |
| `{method}/energy_avg.csv` | Quick per-method sanity checks |
| `{method}/time_avg.csv` | Quick per-method sanity checks |
| `inputs/input.py` | Understand benchmark parameters (`test_n=50`) |
| `system_info.json` | Document measurement context in reports |

### 8.3 Files to exclude from Pipeline 1 training

| Files | Reason |
|-------|--------|
| `analysis/*.csv` | Contain normalized scores and GreenScore — downstream of raw prediction |
| `analysis/green_score_ranking.csv` | Method-level ranking, not run-level targets |

### 8.4 Pipeline 1 workflow (reference)

```
Input:  algorithm + method
   ↓
Model:  Multi-output regression on 3,750-row master dataset
   ↓
Output: predicted energy, time, carbon
   ↓
Apply:  normalization (§6.2) + GreenScore formula (§6.3)
   ↓
Final:  GreenScore
```

---

## 9. Pipeline 2: GreenScore Prediction — File Selection

**Goal:** Predict `GreenScore` directly from `energy`, `time`, `carbon`.

### 9.1 Primary training files (required)

| File | Role |
|------|------|
| `aggregate/energy_com.csv` | Feature: energy (μJ) |
| `aggregate/time_com.csv` | Feature: time (s) |
| `aggregate/carbon_footprint.csv` | Feature: carbon (gCO₂eq) |

Melt these three wide-format files into **75 long-format rows**, then compute or attach GreenScore labels.

### 9.2 Ground-truth label files (required for training targets)

| File | Role |
|------|------|
| `analysis/energy_nom_score.csv` | Normalized energy per algorithm–method |
| `analysis/time_nom_score.csv` | Normalized time per algorithm–method |
| `analysis/carbon_nom_score.csv` | Normalized carbon per algorithm–method |

**Target construction (per algorithm–method row):**

```
greenscore = 0.4 × energy_nom + 0.4 × carbon_nom + 0.2 × time_nom
```

This yields **75 GreenScore labels** — one per algorithm–method pair. Alternatively, recompute normalization from aggregate files to avoid depending on pre-computed analysis files.

### 9.3 Supporting / validation files (recommended)

| File | Purpose |
|------|---------|
| `analysis/green_score_ranking.csv` | Verify method-level GreenScore (5 rows — different granularity) |
| `analysis/green_score_components_means.csv` | Cross-check component means |
| `analysis/std_summary.csv` | Understand metric variance per method |
| `analysis/energy_vs_carbon_vs_time.csv` | Method-level EDA context |

### 9.4 Files to exclude from Pipeline 2 feature set

| Files | Reason |
|-------|--------|
| Raw `{method}/energy/*.csv`, `{method}/time/*.csv` | Run-level data; Pipeline 2 operates on aggregated metrics |
| `algorithm`, `method` as features | Pipeline 2 spec uses only energy, time, carbon as inputs |

### 9.5 Pipeline 2 workflow (reference)

```
Input:  energy + time + carbon  (from aggregate or user measurement)
   ↓
Model:  Regression on 75-row aggregated dataset
   ↓
Output: predicted GreenScore
```

**Note on granularity:** The 75-row dataset provides per-algorithm–method GreenScores. The `analysis/green_score_ranking.csv` file provides **method-level** scores (5 rows) averaged across algorithms — use the appropriate level depending on inference requirements.

---

## 10. Quick Reference Tables

### File → Pipeline mapping

| File pattern | Pipeline 1 | Pipeline 2 |
|--------------|:----------:|:----------:|
| `{method}/energy/*.csv` (raw) | ✅ Train | ❌ |
| `{method}/time/*.csv` (raw) | ✅ Train | ❌ |
| `{method}/energy_avg.csv` | ✅ Validate | ❌ |
| `{method}/time_avg.csv` | ✅ Validate | ❌ |
| `aggregate/energy_com.csv` | ✅ Validate | ✅ Features |
| `aggregate/time_com.csv` | ✅ Validate | ✅ Features |
| `aggregate/carbon_footprint.csv` | ✅ Validate | ✅ Features |
| `analysis/*_nom_score.csv` | ❌ | ✅ Labels |
| `analysis/green_score_ranking.csv` | ❌ | ✅ Validate |
| `analysis/std_summary.csv` | ❌ | ○ Optional EDA |
| `inputs/*` | ○ Context | ○ Context |
| `system_info.json` | ○ Context | ○ Context |

✅ = use directly · ❌ = do not use · ○ = optional context

### Expected processed outputs (future phases)

| Output file | Rows | Built from |
|-------------|------|------------|
| `data/processed/master_dataset.csv` | 3,750 | Raw energy + time + derived carbon |
| `data/processed/aggregated_dataset.csv` | 75 | Aggregate files + computed GreenScore |

---

## 11. Open Questions for Implementation

1. **150-row ctypes energy files:** When building the master dataset, should extra energy readings for `knn` and `strassen` under `ctypes` be truncated to 50, averaged, or kept as 150 rows with duplicated run indices handled explicitly?
2. **GreenScore label granularity for Pipeline 2:** Train on 75 per-algorithm–method scores, or on 5 method-level scores from `green_score_ranking.csv`? The development plan specifies 75 rows.
3. **Normalization at inference:** Pipeline 1 must apply per-algorithm min–max normalization using bounds from the **full training set** before computing GreenScore. Store normalization parameters alongside the model.

---

## 12. Citation

```bibtex
@misc{python_energy_microscope_2025,
  title = {Python Energy Microscope Dataset},
  author = {Shadab Turja, M. F. and contributors},
  year = {2025}
}
```

Related publication: *"Python Under the Microscope: A Comparative Energy Analysis of Execution Methods"* (see `docs/Python_Under_the_Microscope_A_Comparative_Energy_Analysis_of_Execution_Methods_Paper.pdf`).
