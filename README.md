# GreenScoreLite — Read Everything (Full Project Guide)

**Purpose of this document:** A complete walkthrough of the GreenScoreLite project — what it does, every folder and file, how the processes connect, and **how to present it to your teacher**.

---

## Table of Contents

1. [Project Summary (30-Second Elevator Pitch)](#1-project-summary-30-second-elevator-pitch)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [What We Built (High-Level)](#3-what-we-built-high-level)
4. [End-to-End Process Flow](#4-end-to-end-process-flow)
5. [Complete Folder & File Map](#5-complete-folder--file-map)
6. [Phase-by-Phase Explanation](#6-phase-by-phase-explanation)
7. [The Dataset](#7-the-dataset)
8. [GreenScore Formula (Original Methodology)](#8-greenscore-formula-original-methodology)
9. [Pipeline 1: Benchmark Imputation](#9-pipeline-1-benchmark-imputation)
10. [Pipeline 2: GreenScore Prediction](#10-pipeline-2-greenscore-prediction)
11. [Source Code Reference (Every `.py` File)](#11-source-code-reference-every-py-file)
12. [Models, Reports & Figures](#12-models-reports--figures)
13. [How to Run Everything](#13-how-to-run-everything)
14. [Teacher Presentation Script (Step-by-Step)](#14-teacher-presentation-script-step-by-step)
15. [Key Results to Mention](#15-key-results-to-mention)
16. [Limitations & Honest Discussion Points](#16-limitations--honest-discussion-points)
17. [Suggested Demo Commands (Live)](#17-suggested-demo-commands-live)
18. [Checklist Before Presentation](#18-checklist-before-presentation)

---

## 1. Project Summary (30-Second Elevator Pitch)

> **GreenScoreLite** is a machine learning system that estimates Python code sustainability using the *Python Under the Microscope* benchmark dataset. It implements **two pipelines**: Pipeline 1 predicts missing benchmark measurements (energy, time, carbon) from algorithm + execution method, then computes the original GreenScore. Pipeline 2 predicts GreenScore directly from energy, time, and carbon. The project includes full data preprocessing, model training, evaluation, saved models, inference scripts, tests, and publication-quality figures.

---

## 2. Problem Statement & Motivation

### The original problem
The research paper *"Python Under the Microscope"* introduces **GreenScore** — a sustainability metric combining energy, carbon, and execution time for Python code across different execution methods (CPython, ctypes, Cython, etc.).

To compute GreenScore the traditional way, you must:
1. Run **15 benchmark algorithms**
2. Repeat each benchmark **50 times**
3. Measure energy, time, and carbon
4. Normalize and apply the weighted GreenScore formula

This is **expensive and time-consuming**.

### Our ML solution
| Scenario | Pipeline | What it does |
|----------|----------|--------------|
| User knows algorithm + method but has no benchmark data | **Pipeline 1** | Predict energy, time, carbon → compute GreenScore |
| User already has energy, time, carbon measurements | **Pipeline 2** | Predict GreenScore directly |

### Academic references in this project
| Document | Location |
|----------|----------|
| Project proposal | `docs/AI Lab Project Proposal (GreenScoreLite).pdf` |
| Research paper | `docs/Python_Under_the_Microscope_A_Comparative_Energy_Analysis_of_Execution_Methods_Paper.pdf` |
| Development plan | `docs/DEVELOPMENT_PLAN.md` |
| Dataset deep-dive | `docs/DATASET_ANALYSIS.md` |

---

## 3. What We Built (High-Level)

```
Raw Dataset (archive.zip)
        ↓
   Data Loading & Cleaning
        ↓
   master_dataset.csv (3,750 rows)  +  aggregated_dataset.csv (75 rows)
        ↓
   GreenScore Implementation (verified against paper)
        ↓
   Pipeline 1 Training ──────────→  benchmark_imputation.pkl
   Pipeline 2 Training ──────────→  greenscore_predictor.pkl
        ↓
   Inference Scripts + Evaluation Reports + Figures + Tests
```

### Technologies used
- **Python 3.14** (project virtual environment in `.venv/`)
- **Pandas, NumPy** — data handling
- **Scikit-learn** — ML models, preprocessing, cross-validation
- **Matplotlib, Seaborn** — figures
- **Joblib** — model persistence
- **Jupyter** — interactive training notebook

---

## 4. End-to-End Process Flow

```mermaid
flowchart TD
    A[data/raw/archive.zip] --> B[src/data_loader.py]
    B --> C[src/build_dataset.py]
    C --> D[data/processed/master_dataset.csv]
    C --> E[data/processed/aggregated_dataset.csv]
    D --> F[src/pipeline1.py]
    E --> G[src/pipeline2.py]
    F --> H[models/benchmark_imputation.pkl]
    G --> I[models/greenscore_predictor.pkl]
    H --> J[src/inference/pipeline1_predict.py]
    I --> K[src/inference/pipeline2_predict.py]
    J --> L[src/greenscore.py]
    F --> M[reports/pipeline1_results.md]
    G --> N[reports/pipeline2_results.md]
    M --> O[src/generate_figures.py]
    N --> O
    O --> P[reports/figures/]
```

### Process in plain language

| Step | What happens | File(s) involved |
|------|--------------|------------------|
| 1 | Extract and load 150 raw CSV benchmark files | `data_loader.py` |
| 2 | Clean, deduplicate, derive carbon, save master dataset | `build_dataset.py` |
| 3 | Aggregate to 75 algorithm-method rows + GreenScore labels | `build_dataset.py` |
| 4 | Implement original GreenScore formula | `greenscore.py` |
| 5 | Train Pipeline 1 models, pick best, save | `pipeline1.py` |
| 6 | Train Pipeline 2 models, pick best, save | `pipeline2.py` |
| 7 | Expose prediction APIs for both pipelines | `src/inference/` |
| 8 | Generate comparison figures | `generate_figures.py` |
| 9 | Verify GreenScore with unit tests | `tests/test_greenscore.py` |

---

## 5. Complete Folder & File Map

```
GreenScoreLite_Final/
│
├── read_everything.md          ← THIS FILE (master guide)
├── PROJECT_CONTEXT.md          ← Short project goal summary
├── README.md                   ← Project readme (can be expanded)
├── requirements.txt            ← Python dependencies
├── .venv/                      ← Virtual environment (DO NOT present this folder; just mention it)
│
├── docs/                       ← Documentation & research papers
│   ├── DATASET_ANALYSIS.md     ← Full dataset inventory (170 CSVs explained)
│   ├── DEVELOPMENT_PLAN.md     ← 14-phase project plan
│   ├── AI Lab Project Proposal (GreenScoreLite).pdf
│   └── Python_Under_the_Microscope_..._Paper.pdf
│
├── data/
│   ├── raw/
│   │   ├── archive.zip         ← Original dataset download
│   │   └── archive_extracted/  ← Unzipped raw data (170 CSVs + metadata)
│   └── processed/
│       ├── master_dataset.csv  ← 3,750 rows (Pipeline 1 training data)
│       └── aggregated_dataset.csv ← 75 rows (Pipeline 2 training data)
│
├── src/                        ← All Python source code
│   ├── data_loader.py          ← Load raw CSVs → master dataframe
│   ├── build_dataset.py        ← Clean data → save both processed CSVs
│   ├── greenscore.py           ← Original GreenScore formula
│   ├── pipeline1.py            ← Pipeline 1 training
│   ├── pipeline2.py            ← Pipeline 2 training
│   ├── generate_figures.py       ← Publication-quality plots
│   └── inference/
│       ├── __init__.py
│       ├── pipeline1_predict.py ← Live Pipeline 1 predictions
│       └── pipeline2_predict.py ← Live Pipeline 2 predictions
│
├── models/                     ← Saved trained models
│   ├── benchmark_imputation.pkl    ← Pipeline 1 best model (RandomForest)
│   └── greenscore_predictor.pkl    ← Pipeline 2 best model (ElasticNet)
│
├── notebooks/
│   └── pipeline1_training.ipynb    ← Interactive Pipeline 1 training & plots
│
├── reports/
│   ├── pipeline1_results.md        ← Pipeline 1 evaluation report
│   ├── pipeline1_results.json      ← Pipeline 1 metrics (machine-readable)
│   ├── pipeline2_results.md        ← Pipeline 2 evaluation report
│   ├── pipeline2_results.json      ← Pipeline 2 metrics (machine-readable)
│   └── figures/
│       ├── model_comparison.png
│       ├── mae_comparison.png
│       ├── rmse_comparison.png
│       ├── r2_comparison.png
│       ├── feature_importance_pipeline1.png
│       └── feature_importance_pipeline2.png
│
└── tests/
    └── test_greenscore.py          ← Unit tests for GreenScore implementation
```

---

## 6. Phase-by-Phase Explanation

This maps directly to `docs/DEVELOPMENT_PLAN.md`:

| Phase | Title | Status | What was done |
|-------|-------|--------|---------------|
| 0 | Project Setup | ✅ | Folder structure, requirements, docs |
| 1 | Dataset Investigation | ✅ | `docs/DATASET_ANALYSIS.md` |
| 2 | Master Dataset | ✅ | `data_loader.py` → `master_dataset.csv` |
| 3 | GreenScore Reconstruction | ✅ | `greenscore.py` + unit tests |
| 4 | Aggregated Dataset | ✅ | `build_dataset.py` → `aggregated_dataset.csv` |
| 5 | EDA | ✅ | Figures in `reports/figures/` |
| 6 | Feature Engineering | ✅ | OneHotEncoder (P1), StandardScaler (P2) |
| 7 | Pipeline 1 Development | ✅ | `pipeline1.py`, notebook, results |
| 8 | Pipeline 1 Integration | ✅ | `pipeline1_predict.py` + GreenScore |
| 9 | Pipeline 2 Development | ✅ | `pipeline2.py`, results |
| 10 | Model Comparison | ✅ | Reports + comparison figures |
| 11 | Inference Layer | ✅ | `src/inference/` |
| 12 | Visualization | ✅ | `generate_figures.py` |
| 13–14 | Validation & Report | 🔶 | Ready for your AI Lab report |

---

## 7. The Dataset

### Source
- **Name:** Python Energy Microscope Dataset
- **Archive:** `data/raw/archive.zip`
- **Extracted to:** `data/raw/archive_extracted/`

### Dimensions
| Dimension | Count |
|-----------|-------|
| Benchmark algorithms | 15 |
| Execution methods | 5 |
| Runs per algorithm-method pair | 50 |
| Raw energy + time CSV files | 150 |
| Total CSV files in archive | 170 |

### 15 Algorithms
`K_Nucleotide`, `binary_trees`, `fannkuch_redux`, `fasta`, `hanoi`, `knn`, `mandelbrot`, `n_queens`, `nbody`, `pi_digits`, `regex_redux`, `reverse_complement`, `sieve`, `spectral_norm`, `strassen`

### 5 Execution Methods
| Method | Description |
|--------|-------------|
| `cpython` | Standard Python interpreter |
| `ctypes` | C foreign function interface |
| `cython` | Compiled Cython extensions |
| `pycompile` | Pre-compiled bytecode |
| `pypy` | PyPy JIT interpreter |

### Raw data folder structure (inside `archive_extracted/`)
```
archive_extracted/
├── aggregate/          ← Pre-computed averages (energy, time, carbon)
├── analysis/           ← Normalized scores & GreenScore rankings (reference)
├── cpython/            ← Raw energy/ + time/ CSVs per algorithm
├── ctypes/             ← Same structure
├── cython/             ← Same structure
├── pycompile/          ← Same structure
├── pypy/               ← Same structure
├── inputs/             ← Benchmark config scripts
└── system_info.json    ← Hardware/software test environment
```

### Processed datasets we created

#### `master_dataset.csv` — 3,750 rows
Used by **Pipeline 1**.

| Column | Description | Unit |
|--------|-------------|------|
| `algorithm` | Benchmark name | — |
| `method` | Execution method | — |
| `run` | Run number (1–50) | — |
| `energy` | CPU package energy | μJ |
| `time` | Execution time | seconds |
| `carbon` | Derived carbon footprint | gCO₂eq |

**How carbon is derived:**
```
carbon = (energy_μJ / 1,000,000) × 0.000475
```

#### `aggregated_dataset.csv` — 75 rows
Used by **Pipeline 2**.

| Column | Description |
|--------|-------------|
| `algorithm` | Benchmark name |
| `method` | Execution method |
| `avg_energy` | Mean energy across 50 runs |
| `avg_time` | Mean time across 50 runs |
| `avg_carbon` | Mean carbon across 50 runs |
| `greenscore` | Original formula GreenScore label |

---

## 8. GreenScore Formula (Original Methodology)

Implemented in `src/greenscore.py` and verified by `tests/test_greenscore.py` against the paper's reference files.

### Step 1: Normalize (per algorithm, across 5 methods)
```
normalized = (value - min) / (max - min)
```
- **0.0** = best (lowest energy/time/carbon)
- **1.0** = worst (highest)

### Step 2: Weighted sum
```
GreenScore = 0.4 × norm_energy + 0.4 × norm_carbon + 0.2 × norm_time
```

### Important
- **Lower GreenScore = more sustainable**
- Best method in the original study: **ctypes** (GreenScore ≈ 0.19)
- Worst method: **cpython** (GreenScore ≈ 0.85)

### Functions in `greenscore.py`
| Function | Purpose |
|----------|---------|
| `normalize_metrics(df)` | Adds `norm_energy`, `norm_time`, `norm_carbon` columns |
| `calculate_greenscore(...)` | Applies the 0.4/0.4/0.2 weighted formula |

---

## 9. Pipeline 1: Benchmark Imputation

### Purpose
Predict missing benchmark measurements when the user only knows **which algorithm** and **which execution method** they are using.

### Training configuration
| Setting | Value |
|---------|-------|
| Training file | `data/processed/master_dataset.csv` |
| Features | `algorithm`, `method` |
| Targets | `energy`, `time`, `carbon` |
| Preprocessing | `OneHotEncoder` |
| Wrapper | `MultiOutputRegressor` (predicts all 3 targets at once) |
| Train/test split | 80/20 (3,000 / 750 rows) |
| Cross-validation | 5-fold |
| Metrics | MAE, RMSE, R² |

### Models tested
1. Ridge
2. KNN
3. RandomForest
4. ExtraTrees
5. GradientBoosting

### Best model: **RandomForest**
| Metric | Test value |
|--------|------------|
| Mean R² | **0.9986** |
| Mean MAE | 530,013 |
| Mean RMSE | 1,206,182 |
| Energy R² | 0.9981 |
| Time R² | 0.9997 |
| Carbon R² | 0.9981 |

### Saved artifact
`models/benchmark_imputation.pkl` — contains the full sklearn Pipeline + metadata

### Full workflow (training → inference)
```
Input: algorithm + method
    ↓
benchmark_imputation.pkl (RandomForest)
    ↓
Predicted: energy, time, carbon
    ↓
greenscore.py (original normalization + formula)
    ↓
Output: energy, time, carbon, greenscore
```

### Key files
| File | Role |
|------|------|
| `src/pipeline1.py` | Training script |
| `notebooks/pipeline1_training.ipynb` | Interactive notebook version |
| `src/inference/pipeline1_predict.py` | Inference API |
| `reports/pipeline1_results.md` | Results report |

---

## 10. Pipeline 2: GreenScore Prediction

### Purpose
Predict GreenScore directly when the user **already has** energy, time, and carbon values.

### Training configuration
| Setting | Value |
|---------|-------|
| Training file | `data/processed/aggregated_dataset.csv` |
| Features | `energy`, `time`, `carbon` |
| Target | `greenscore` |
| Preprocessing | `StandardScaler` |
| Train/test split | 80/20 (60 / 15 rows) |
| Cross-validation | 5-fold |
| Metrics | MAE, RMSE, R² |

### Models tested
1. LinearRegression
2. Ridge
3. ElasticNet
4. RandomForest
5. ExtraTrees
6. GradientBoosting

### Best model: **ElasticNet**
| Metric | Test value |
|--------|------------|
| R² | -0.0351 (best among candidates) |
| MAE | 0.3283 |
| RMSE | 0.3643 |

### Why Pipeline 2 scores are lower
Explain this honestly to your teacher:
- GreenScore uses **per-algorithm normalization**, but Pipeline 2 only receives raw energy/time/carbon **without algorithm context**
- Only **75 training rows** (very small dataset)
- The relationship between raw metrics and GreenScore is **nonlinear** and algorithm-dependent

Pipeline 1 performs much better because algorithm + method are explicit features with 3,750 training rows.

### Saved artifact
`models/greenscore_predictor.pkl`

### Key files
| File | Role |
|------|------|
| `src/pipeline2.py` | Training script |
| `src/inference/pipeline2_predict.py` | Inference API |
| `reports/pipeline2_results.md` | Results report |

---

## 11. Source Code Reference (Every `.py` File)

### `src/data_loader.py`
**What it does:** Loads all 150 raw energy/time CSV files from the archive, joins them on `run`, derives carbon, builds the master dataframe.

**Key functions:**
| Function | Purpose |
|----------|---------|
| `build_master_dataset()` | Returns 3,750-row DataFrame |
| `save_master_dataset()` | Writes `master_dataset.csv` |
| `derive_carbon()` | Applies carbon conversion formula |

**Run:**
```bash
python src/data_loader.py
```

---

### `src/build_dataset.py`
**What it does:** Cleans the master dataset (types, duplicates, missing values) and builds the aggregated dataset with GreenScore labels.

**Key functions:**
| Function | Purpose |
|----------|---------|
| `clean_master_dataset()` | Remove duplicates, handle nulls |
| `build_aggregated_dataset()` | Group by algorithm+method, compute averages + GreenScore |
| `save_datasets()` | Saves both processed CSVs |

**Run:**
```bash
python src/build_dataset.py
```

---

### `src/greenscore.py`
**What it does:** Implements the **original** GreenScore calculation from the research paper.

**Key functions:**
| Function | Purpose |
|----------|---------|
| `normalize_metrics()` | Min-max scale per algorithm |
| `calculate_greenscore()` | Weighted 0.4/0.4/0.2 formula |

---

### `src/pipeline1.py`
**What it does:** Trains all 5 Pipeline 1 models, evaluates with 5-fold CV + test split, saves best model and report.

**Run:**
```bash
python src/pipeline1.py
```

---

### `src/pipeline2.py`
**What it does:** Trains all 6 Pipeline 2 models, evaluates, saves best model and report.

**Run:**
```bash
python src/pipeline2.py
```

---

### `src/generate_figures.py`
**What it does:** Creates all publication-quality comparison and feature-importance plots.

**Run:**
```bash
python src/generate_figures.py
```

---

### `src/inference/pipeline1_predict.py`
**What it does:** Live inference for Pipeline 1.

**Input:** `algorithm`, `method`  
**Output:** `energy`, `time`, `carbon`, `greenscore`

**Python usage:**
```python
import sys
sys.path.insert(0, "src")
from inference.pipeline1_predict import predict

result = predict(algorithm="knn", method="ctypes")
print(result)
```

**CLI:**
```bash
python src/inference/pipeline1_predict.py knn ctypes
```

---

### `src/inference/pipeline2_predict.py`
**What it does:** Live inference for Pipeline 2.

**Input:** `energy`, `time`, `carbon`  
**Output:** `greenscore`

**Python usage:**
```python
from inference.pipeline2_predict import predict

result = predict(energy=76346.22, time=0.0112, carbon=3.626e-05)
print(result)
```

**CLI:**
```bash
python src/inference/pipeline2_predict.py 76346.22 0.0112 0.0000362
```

---

### `tests/test_greenscore.py`
**What it does:** 11 unit tests verifying GreenScore matches the paper's reference analysis files exactly.

**Run:**
```bash
python -m unittest tests.test_greenscore -v
```

---

## 12. Models, Reports & Figures

### Saved models (`models/`)

| File | Pipeline | Best algorithm | Size / contents |
|------|----------|----------------|---------------|
| `benchmark_imputation.pkl` | 1 | RandomForest | Full sklearn Pipeline (OneHotEncoder + MultiOutputRegressor) + metadata |
| `greenscore_predictor.pkl` | 2 | ElasticNet | Full sklearn Pipeline (StandardScaler + ElasticNet) + metadata |

### Reports (`reports/`)

| File | Contents |
|------|----------|
| `pipeline1_results.md` | Human-readable model comparison table |
| `pipeline1_results.json` | Exact metrics for all models (for figures/scripts) |
| `pipeline2_results.md` | Human-readable model comparison table |
| `pipeline2_results.json` | Exact metrics for all models |

### Figures (`reports/figures/`)

| Figure | What to say when presenting |
|--------|----------------------------|
| `model_comparison.png` | "This compares test R² across all models in both pipelines." |
| `mae_comparison.png` | "Lower MAE is better. Pipeline 1 uses log scale because energy values are huge." |
| `rmse_comparison.png` | "Same as MAE — shows error magnitude." |
| `r2_comparison.png` | "R² near 1.0 means excellent fit. Pipeline 1 models score ~0.99." |
| `feature_importance_pipeline1.png` | "Shows which algorithms and methods matter most for RandomForest." |
| `feature_importance_pipeline2.png` | "Shows which input metric (energy/time/carbon) ElasticNet weights most." |

---

## 13. How to Run Everything

### One-time setup
```bash
cd GreenScoreLite_Final
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
```

### Full pipeline (in order)
```bash
# 1. Build datasets
python src/build_dataset.py

# 2. Verify GreenScore implementation
python -m unittest tests.test_greenscore -v

# 3. Train Pipeline 1
python src/pipeline1.py

# 4. Train Pipeline 2
python src/pipeline2.py

# 5. Generate figures
python src/generate_figures.py

# 6. Test inference
python src/inference/pipeline1_predict.py binary_trees cpython
python src/inference/pipeline2_predict.py 76346.22 0.0112 0.0000362
```

### Jupyter notebook
```bash
# Select kernel: .venv Python 3.14
# Open: notebooks/pipeline1_training.ipynb
# Run all cells
```

---

## 14. Teacher Presentation Script (Step-by-Step)

Use this as your **presentation order** (recommended: 15–20 minutes).

---

### Slide 1: Introduction (1 min)
**Say:**
> "My project is GreenScoreLite. It uses machine learning on the Python Under the Microscope dataset to estimate code sustainability. The dataset measures energy, execution time, and carbon footprint for 15 algorithms across 5 Python execution methods. I built two ML pipelines to reduce the need for expensive full benchmarking."

**Show:** `PROJECT_CONTEXT.md` or `docs/AI Lab Project Proposal (GreenScoreLite).pdf`

---

### Slide 2: Problem & Motivation (2 min)
**Say:**
> "Computing GreenScore traditionally requires running 15 benchmarks × 5 methods × 50 runs = 3,750 measurements. My project asks: can ML predict these values instead? Pipeline 1 predicts energy, time, and carbon from algorithm + method. Pipeline 2 predicts GreenScore directly from the three metrics."

**Show:** Section 2 of this document or the proposal PDF

---

### Slide 3: Dataset (2 min)
**Say:**
> "The raw data is in archive.zip — 170 CSV files. I documented everything in DATASET_ANALYSIS.md. I built two processed datasets: master_dataset with 3,750 run-level rows for Pipeline 1, and aggregated_dataset with 75 algorithm-method averages for Pipeline 2."

**Show:**
- `docs/DATASET_ANALYSIS.md` (folder structure section)
- `data/processed/master_dataset.csv` (first few rows)
- `data/processed/aggregated_dataset.csv` (first few rows)

---

### Slide 4: Data Preprocessing (2 min)
**Say:**
> "data_loader.py loads 150 raw CSVs, joins energy and time on run number, and derives carbon using the paper's conversion factor. build_dataset.py cleans the data — removes duplicates, handles missing values, and creates the aggregated dataset with GreenScore labels."

**Show:** `src/data_loader.py`, `src/build_dataset.py`  
**Optional demo:**
```bash
python src/build_dataset.py
```

---

### Slide 5: GreenScore Implementation (2 min)
**Say:**
> "I implemented the original GreenScore formula from the research paper: min-max normalization per algorithm, then GreenScore = 0.4×energy + 0.4×carbon + 0.2×time. I verified it with 11 unit tests against the paper's reference analysis files — all pass."

**Show:** `src/greenscore.py`  
**Demo:**
```bash
python -m unittest tests.test_greenscore -v
```

---

### Slide 6: Pipeline 1 — Training (3 min)
**Say:**
> "Pipeline 1 uses algorithm and method as features with OneHotEncoding. It predicts three targets simultaneously using MultiOutputRegressor. I tested 5 models with 80/20 split and 5-fold cross-validation. RandomForest won with R² = 0.9986 on the test set."

**Show:**
- `src/pipeline1.py`
- `reports/pipeline1_results.md`
- `reports/figures/r2_comparison.png`

**Optional demo:** Run notebook `notebooks/pipeline1_training.ipynb`

---

### Slide 7: Pipeline 1 — Inference (1 min)
**Say:**
> "At inference time, the user provides algorithm and method. The model predicts energy, time, and carbon. Then the original GreenScore formula is applied using reference normalization bounds from the aggregated dataset."

**Demo:**
```bash
python src/inference/pipeline1_predict.py knn ctypes
```

**Expected output:** A table with energy, time, carbon, greenscore.

---

### Slide 8: Pipeline 2 — Training (2 min)
**Say:**
> "Pipeline 2 takes energy, time, and carbon as input and predicts GreenScore directly. It uses the 75-row aggregated dataset. I tested 6 regression models. ElasticNet performed best, though R² is near zero because GreenScore depends on per-algorithm normalization that isn't available at inference time."

**Show:**
- `src/pipeline2.py`
- `reports/pipeline2_results.md`

---

### Slide 9: Pipeline 2 — Inference (1 min)
**Demo:**
```bash
python src/inference/pipeline2_predict.py 76346.22 0.0112 0.0000362
```

---

### Slide 10: Results & Figures (2 min)
**Say:**
> "Pipeline 1 is highly accurate — tree-based models achieve R² above 0.99. Pipeline 2 is harder due to the small dataset and missing algorithm context. Feature importance shows algorithm identity dominates Pipeline 1 predictions, while energy is the strongest signal in Pipeline 2."

**Show all figures in `reports/figures/`**

---

### Slide 11: Conclusion (1 min)
**Say:**
> "GreenScoreLite successfully demonstrates that ML can impute benchmark measurements with high accuracy and integrate with the original GreenScore methodology. Pipeline 1 is production-ready for sustainability estimation. Pipeline 2 shows the limits of predicting GreenScore without algorithm context. Future work could add algorithm as a feature or use more training data."

---

## 15. Key Results to Mention

### Pipeline 1 (strong result — emphasize this)
- **Best model:** RandomForest
- **Test R²:** 0.9986
- **Time prediction R²:** 0.9997
- **Practical meaning:** Given algorithm + method, we can predict energy/time/carbon with near-perfect accuracy on this dataset

### Pipeline 2 (honest result)
- **Best model:** ElasticNet
- **Test MAE:** 0.328 (on a 0–1 GreenScore scale)
- **Test R²:** -0.035
- **Practical meaning:** Direct GreenScore prediction is feasible but limited; Pipeline 1 + original formula is the better approach

### GreenScore verification
- All 11 unit tests pass
- Method-level ranking matches paper: **ctypes best, cpython worst**

---

## 16. Limitations & Honest Discussion Points

Your teacher may ask these — be ready:

| Question | Answer |
|----------|--------|
| Why is Pipeline 2 R² negative? | GreenScore is computed with per-algorithm normalization. Pipeline 2 only gets raw energy/time/carbon without knowing which algorithm they belong to. With only 75 rows, the model cannot learn this nonlinear mapping well. |
| Why RandomForest for Pipeline 1? | It had the highest test R² (0.9986), slightly beating ExtraTrees and KNN. Tree models handle the categorical OneHot features well. |
| Is the model overfitting? | Pipeline 1 CV R² (0.9985) matches test R² (0.9986) — very consistent. Pipeline 2 CV and test are both poor, so it's not overfitting; it's underfitting due to limited data. |
| Can this work on new algorithms? | Only if the algorithm was in the training set (15 known benchmarks). Unknown algorithms would need retraining. |
| What is carbon? | Not measured directly — derived from energy using `(energy_J) × 0.000475 gCO₂eq/J`. |

---

## 17. Suggested Demo Commands (Live)

Run these in order during a live demo:

```bash
# Activate environment
cd GreenScoreLite_Final
source .venv/bin/activate

# Show datasets exist
wc -l data/processed/*.csv

# Verify GreenScore tests pass
python -m unittest tests.test_greenscore -v

# Pipeline 1 live prediction
python src/inference/pipeline1_predict.py binary_trees cpython

# Pipeline 2 live prediction
python src/inference/pipeline2_predict.py 388241210.72 78.11 0.1844

# Show saved models exist
ls -lh models/

# Show figures
open reports/figures/model_comparison.png   # macOS
```

---

## 18. Checklist Before Presentation

- [ ] Virtual environment works (`.venv` activated)
- [ ] `data/processed/master_dataset.csv` exists (3,751 lines including header)
- [ ] `data/processed/aggregated_dataset.csv` exists (76 lines including header)
- [ ] `models/benchmark_imputation.pkl` exists
- [ ] `models/greenscore_predictor.pkl` exists
- [ ] `reports/figures/` contains 6 PNG files
- [ ] Unit tests pass: `python -m unittest tests.test_greenscore -v`
- [ ] Inference scripts run without error
- [ ] Jupyter notebook kernel set to `.venv` Python 3.14
- [ ] PDF proposal and research paper available in `docs/`

---

## Quick Reference Card

| I want to… | Go to… |
|------------|--------|
| Understand the dataset | `docs/DATASET_ANALYSIS.md` |
| See the project plan | `docs/DEVELOPMENT_PLAN.md` |
| Rebuild datasets | `python src/build_dataset.py` |
| Train Pipeline 1 | `python src/pipeline1.py` |
| Train Pipeline 2 | `python src/pipeline2.py` |
| Predict with Pipeline 1 | `python src/inference/pipeline1_predict.py <algo> <method>` |
| Predict with Pipeline 2 | `python src/inference/pipeline2_predict.py <E> <T> <C>` |
| See Pipeline 1 results | `reports/pipeline1_results.md` |
| See Pipeline 2 results | `reports/pipeline2_results.md` |
| See all figures | `reports/figures/` |
| Run interactive training | `notebooks/pipeline1_training.ipynb` |
| Verify GreenScore formula | `python -m unittest tests.test_greenscore -v` |
| Present to teacher | Follow [Section 14](#14-teacher-presentation-script-step-by-step) |

---

*GreenScoreLite — Python Under the Microscope ML Project*  
*Dataset: 15 algorithms × 5 methods × 50 runs = 3,750 measurements*  
*Pipelines: Benchmark Imputation (Pipeline 1) + GreenScore Prediction (Pipeline 2)*
