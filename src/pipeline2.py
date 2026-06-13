"""Pipeline 2: GreenScore prediction model training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["energy", "time", "carbon"]
TARGET_COLUMN = "greenscore"
COLUMN_RENAME = {
    "avg_energy": "energy",
    "avg_time": "time",
    "avg_carbon": "carbon",
}
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

MODEL_BUILDERS: dict[str, Any] = {
    "LinearRegression": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(alpha=1.0),
    "ElasticNet": lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=RANDOM_STATE),
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
    ),
    "ExtraTrees": lambda: ExtraTreesRegressor(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
    ),
    "GradientBoosting": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_training_data(data_path: Path | None = None) -> pd.DataFrame:
    data_path = data_path or project_root() / "data" / "processed" / "aggregated_dataset.csv"
    df = pd.read_csv(data_path)
    df = df.rename(columns=COLUMN_RENAME)

    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in training data: {sorted(missing)}")
    return df


def build_model_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate_model(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = N_SPLITS,
) -> dict[str, Any]:
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )

    return {
        "mae_mean": float(-cv_results["test_mae"].mean()),
        "mae_std": float(cv_results["test_mae"].std()),
        "rmse_mean": float(-cv_results["test_rmse"].mean()),
        "rmse_std": float(cv_results["test_rmse"].std()),
        "r2_mean": float(cv_results["test_r2"].mean()),
        "r2_std": float(cv_results["test_r2"].std()),
    }


def train_and_evaluate_models(
    data_path: Path | None = None,
) -> tuple[dict[str, Any], Pipeline, str]:
    df = load_training_data(data_path)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    results: dict[str, Any] = {
        "dataset_rows": len(df),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "cv_folds": N_SPLITS,
        "models": {},
    }

    best_model_name = ""
    best_pipeline: Pipeline | None = None
    best_score = -np.inf

    for model_name, builder in MODEL_BUILDERS.items():
        pipeline = build_model_pipeline(builder())
        pipeline.fit(x_train, y_train)

        y_pred = pipeline.predict(x_test)
        test_metrics = evaluate_predictions(y_test.to_numpy(), y_pred)
        cv_metrics = cross_validate_model(pipeline, x_train, y_train)

        results["models"][model_name] = {
            "cross_validation": cv_metrics,
            "test": test_metrics,
        }

        if test_metrics["r2"] > best_score:
            best_score = test_metrics["r2"]
            best_model_name = model_name
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No model was trained successfully.")

    results["best_model"] = best_model_name
    results["selection_metric"] = "test_r2"
    return results, best_pipeline, best_model_name


def save_model(
    pipeline: Pipeline,
    model_name: str,
    results: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    output_path = output_path or project_root() / "models" / "greenscore_predictor.pkl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": pipeline,
        "model_name": model_name,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "results": results,
    }
    joblib.dump(artifact, output_path)
    return output_path


def format_results_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Pipeline 2 Results: GreenScore Prediction",
        "",
        "## Overview",
        "",
        f"- **Dataset:** `data/processed/aggregated_dataset.csv`",
        f"- **Dataset rows:** {results['dataset_rows']}",
        f"- **Train rows:** {results['train_rows']} (80%)",
        f"- **Test rows:** {results['test_rows']} (20%)",
        f"- **Features:** {', '.join(results['features'])} (StandardScaler)",
        f"- **Target:** {results['target']}",
        f"- **Cross-validation:** {results['cv_folds']}-fold",
        f"- **Best model:** {results['best_model']} (selected by test R²)",
        "",
        "## Model Comparison",
        "",
        "### Cross-Validation (5-Fold)",
        "",
        "| Model | MAE | RMSE | R² |",
        "|-------|-----|------|----|",
    ]

    for model_name, model_results in results["models"].items():
        cv = model_results["cross_validation"]
        lines.append(
            f"| {model_name} | "
            f"{cv['mae_mean']:.4f} ± {cv['mae_std']:.4f} | "
            f"{cv['rmse_mean']:.4f} ± {cv['rmse_std']:.4f} | "
            f"{cv['r2_mean']:.4f} ± {cv['r2_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Test Set",
            "",
            "| Model | MAE | RMSE | R² |",
            "|-------|-----|------|----|",
        ]
    )

    for model_name, model_results in results["models"].items():
        test = model_results["test"]
        marker = " **" if model_name == results["best_model"] else ""
        end = "**" if model_name == results["best_model"] else ""
        lines.append(
            f"| {marker}{model_name}{end} | "
            f"{test['mae']:.4f} | {test['rmse']:.4f} | {test['r2']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Saved Artifact",
            "",
            "- `models/greenscore_predictor.pkl` — best model with StandardScaler pipeline",
            "",
        ]
    )
    return "\n".join(lines)


def run_training(
    data_path: Path | None = None,
    model_output: Path | None = None,
    report_output: Path | None = None,
) -> dict[str, Any]:
    results, best_pipeline, best_model_name = train_and_evaluate_models(data_path)
    model_path = save_model(best_pipeline, best_model_name, results, model_output)

    report_output = report_output or project_root() / "reports" / "pipeline2_results.md"
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(format_results_markdown(results), encoding="utf-8")

    metrics_output = report_output.with_name("pipeline2_results.json")
    metrics_output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Best model: {best_model_name}")
    print(f"Saved model to {model_path}")
    print(f"Saved report to {report_output}")
    return results


def main() -> None:
    run_training()


if __name__ == "__main__":
    main()
