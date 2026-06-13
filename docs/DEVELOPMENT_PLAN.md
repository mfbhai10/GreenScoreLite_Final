# GreenScoreLite Development Plan

## Project Overview

Project Name: GreenScoreLite

Goal:
Develop two machine learning pipelines based on the Python Under the Microscope dataset.

Pipeline 1:
Benchmark Imputation Model + Original GreenScore Calculation

Pipeline 2:
Direct GreenScore Prediction Model

The final system should allow users to estimate sustainability metrics and GreenScore with reduced benchmarking requirements.

---

# Phase 0: Project Setup

## Objectives

- Create project structure
- Organize datasets
- Store research documents
- Define development standards

## Tasks

Create folders:

text GreenScoreLite/ │ ├── docs/ ├── data/ │   ├── raw/ │   ├── processed/ │ ├── notebooks/ ├── src/ ├── models/ ├── reports/ │   ├── figures/ │ ├── tests/ │ ├── requirements.txt └── README.md 

Place:

- Project Proposal PDF
- Research Paper PDF
- Dataset archive.zip

inside appropriate folders.

Deliverable:
Project repository initialized.

---

# Phase 1: Dataset Investigation

## Objectives

Understand the complete dataset before writing ML code.

## Tasks

1. Extract archive.zip
2. Identify all CSV files
3. Identify all benchmark algorithms
4. Identify all execution methods
5. Identify all measurement types

Document:

- Folder structure
- File descriptions
- Data relationships
- Missing values
- Duplicate values

Create:

text docs/DATASET_ANALYSIS.md 

Deliverable:
Complete dataset inventory.

---

# Phase 2: Master Dataset Construction

## Objectives

Create a unified dataset from all raw measurements.

## Tasks

Extract:

- Algorithm
- Method
- Run Number
- Energy
- Time
- Carbon

Merge all raw files.

Create:

text data/processed/master_dataset.csv 

Expected size:

Approximately 3750 rows.

Schema:

| algorithm | method | run | energy | time | carbon |
|------------|---------|------|---------|---------|---------|

Deliverable:
Master dataset.

---

# Phase 3: GreenScore Reconstruction

## Objectives

Implement the original GreenScore methodology.

## Tasks

Study:

- Research paper
- Original project

Implement:

1. Metric normalization
2. GreenScore formula

Formula:

GreenScore =
0.4 × Normalized Energy
+ 0.4 × Normalized Carbon
+ 0.2 × Normalized Time

Create:

text src/greenscore.py 

Deliverable:
Verified GreenScore implementation.

---

# Phase 4: Aggregated Dataset Creation

## Objectives

Generate algorithm-level summaries.

## Tasks

Aggregate:

- Average Energy
- Average Time
- Average Carbon

Compute GreenScore.

Create:

text data/processed/aggregated_dataset.csv 

Expected size:

75 rows

(15 algorithms × 5 execution methods)

Schema:

| algorithm | method | energy | time | carbon | greenscore |

Deliverable:
Pipeline 2 dataset.

---

# Phase 5: Exploratory Data Analysis

## Objectives

Understand benchmark behavior.

## Tasks

Generate:

- Distribution plots
- Correlation matrix
- Box plots
- Method comparisons
- Algorithm comparisons

Save figures:

text reports/figures/ 

Deliverable:
EDA report.

---

# Phase 6: Feature Engineering

## Objectives

Prepare data for machine learning.

## Tasks

Encode:

- Algorithm
- Execution Method

Apply:

- OneHotEncoder

Create reusable preprocessing pipeline.

Deliverable:
Reusable feature engineering module.

---

# Phase 7: Pipeline 1 Development

## Benchmark Imputation Model

### Objective

Predict:

- Energy
- Time
- Carbon

using:

- Algorithm
- Method

### Candidate Models

1. Ridge Regression
2. KNN Regressor
3. Random Forest Regressor
4. Extra Trees Regressor
5. Gradient Boosting Regressor

### Methodology

Use:

- MultiOutputRegressor
- 80/20 split
- 5-Fold Cross Validation

Metrics:

- MAE
- RMSE
- R²

Deliverables:

text models/benchmark_imputation.pkl reports/pipeline1_results.md 

---

# Phase 8: Pipeline 1 Integration

## Objective

Reconstruct original workflow.

Workflow:

Input:

Algorithm
Method

↓

Benchmark Imputation Model

↓

Predicted Energy
Predicted Time
Predicted Carbon

↓

Normalization

↓

Original GreenScore Formula

↓

Final GreenScore

Deliverable:
Working Pipeline 1.

---

# Phase 9: Pipeline 2 Development

## GreenScore Prediction Model

### Objective

Predict GreenScore directly.

Features:

- Energy
- Time
- Carbon

Target:

- GreenScore

### Candidate Models

1. Linear Regression
2. Ridge Regression
3. ElasticNet
4. Random Forest
5. Extra Trees
6. Gradient Boosting

Metrics:

- MAE
- RMSE
- R²

Deliverables:

text models/greenscore_predictor.pkl reports/pipeline2_results.md 

---

# Phase 10: Model Comparison

## Objectives

Select best models.

## Tasks

Compare:

- Accuracy
- Error rates
- Generalization
- Training time

Create:

text reports/model_comparison.md 

Deliverable:
Best model selection.

---

# Phase 11: Inference Layer

## Objectives

Create user-facing prediction functions.

### Pipeline 1

Input:

- Algorithm
- Method

Output:

- Energy
- Time
- Carbon
- GreenScore

### Pipeline 2

Input:

- Energy
- Time
- Carbon

Output:

- GreenScore

Deliverables:

text src/inference/ 

---

# Phase 12: Visualization and Reporting

## Objectives

Generate publication-quality figures.

Create:

- MAE comparison chart
- RMSE comparison chart
- R² comparison chart
- Feature importance chart
- Method comparison chart

Save:

text reports/figures/ 

Deliverable:
Final evaluation visuals.

---

# Phase 13: Final Validation

## Objectives

Verify all project requirements.

Checklist:

✓ GreenScore implementation verified

✓ Master dataset created

✓ Aggregated dataset created

✓ Pipeline 1 trained

✓ Pipeline 2 trained

✓ Best models selected

✓ Models saved

✓ Inference scripts working

✓ Evaluation completed

Deliverable:
Project completion review.

---

# Phase 14: AI Lab Report

## Sections

1. Introduction
2. Literature Review
3. Dataset Description
4. Data Preprocessing
5. Feature Engineering
6. Pipeline 1
7. Pipeline 2
8. Model Evaluation
9. Results
10. Discussion
11. Conclusion
12. Future Work

Deliverable:
Final AI Lab Report.

---

# Success Criteria

The project is considered successful if:

1. Pipeline 1 accurately predicts missing benchmark measurements.

2. Pipeline 1 produces GreenScore values close to the original methodology.

3. Pipeline 2 accurately predicts GreenScore directly.

4. Model performance is validated using MAE, RMSE, and R².

5. All models are reproducible and saved for future use.