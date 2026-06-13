# Pipeline 1 Results: Benchmark Imputation

## Overview

- **Dataset rows:** 3750
- **Train rows:** 3000 (80%)
- **Test rows:** 750 (20%)
- **Features:** algorithm, method (OneHotEncoded)
- **Targets:** energy, time, carbon
- **Cross-validation:** 5-fold
- **Best model:** RandomForest (selected by mean test R²)

## Model Comparison

### Cross-Validation (5-Fold)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Ridge | 9152471.7669 ± 347506.5689 | 14927149.8718 ± 751641.6066 | 0.6371 ± 0.0155 |
| KNN | 525892.7646 ± 51450.1197 | 1192633.0714 ± 157125.8305 | 0.9983 ± 0.0004 |
| RandomForest | 495704.3570 ± 42797.1130 | 1130396.3774 ± 126348.6520 | 0.9985 ± 0.0002 |
| ExtraTrees | 495462.6494 ± 42812.2258 | 1130066.8452 ± 126243.6294 | 0.9985 ± 0.0002 |
| GradientBoosting | 1381788.0661 ± 126574.4603 | 2077878.8499 ± 282335.5386 | 0.9927 ± 0.0009 |

### Test Set

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Ridge | 10351224.5336 | 16592858.8430 | 0.6300 |
| KNN | 577385.6152 | 1318857.5788 | 0.9983 |
|  **RandomForest** | 530012.7481 | 1206182.3624 | 0.9986 |
| ExtraTrees | 529570.2800 | 1206313.5555 | 0.9986 |
| GradientBoosting | 1503252.8228 | 2308406.4939 | 0.9932 |

### Per-Target Test Metrics (Best Model)

| Target | MAE | RMSE | R² |
|--------|-----|------|----|
| energy | 1590038.1190 | 3618546.7958 | 0.9981 |
| time | 0.1245 | 0.2895 | 0.9997 |
| carbon | 0.0008 | 0.0017 | 0.9981 |

## Saved Artifact

- `models/benchmark_imputation.pkl` — best model with OneHotEncoder + MultiOutputRegressor pipeline
