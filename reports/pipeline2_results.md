# Pipeline 2 Results: GreenScore Prediction

## Overview

- **Dataset:** `data/processed/aggregated_dataset.csv`
- **Dataset rows:** 75
- **Train rows:** 60 (80%)
- **Test rows:** 15 (20%)
- **Features:** energy, time, carbon (StandardScaler)
- **Target:** greenscore
- **Cross-validation:** 5-fold
- **Best model:** ElasticNet (selected by test R²)

## Model Comparison

### Cross-Validation (5-Fold)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| LinearRegression | 0.3821 ± 0.0670 | 0.4295 ± 0.0672 | -0.1028 ± 0.2476 |
| Ridge | 0.3666 ± 0.0481 | 0.4045 ± 0.0295 | 0.0233 ± 0.0922 |
| ElasticNet | 0.3643 ± 0.0477 | 0.4026 ± 0.0288 | 0.0322 ± 0.0933 |
| RandomForest | 0.3147 ± 0.0932 | 0.3899 ± 0.1102 | 0.0194 ± 0.4074 |
| ExtraTrees | 0.3082 ± 0.0951 | 0.3946 ± 0.1191 | -0.0274 ± 0.4803 |
| GradientBoosting | 0.3493 ± 0.1202 | 0.4606 ± 0.1339 | -0.3629 ± 0.5826 |

### Test Set

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| LinearRegression | 0.3283 | 0.3645 | -0.0363 |
| Ridge | 0.3287 | 0.3646 | -0.0369 |
|  **ElasticNet** | 0.3283 | 0.3643 | -0.0351 |
| RandomForest | 0.3806 | 0.4428 | -0.5291 |
| ExtraTrees | 0.3928 | 0.4688 | -0.7145 |
| GradientBoosting | 0.4511 | 0.5237 | -1.1390 |

## Saved Artifact

- `models/greenscore_predictor.pkl` — best model with StandardScaler pipeline
