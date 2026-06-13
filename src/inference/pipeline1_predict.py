"""Pipeline 1 inference: predict benchmarks and compute GreenScore."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from greenscore import calculate_greenscore, normalize_metrics  # noqa: E402

MODEL_PATH = SRC_ROOT.parent / "models" / "benchmark_imputation.pkl"
REFERENCE_PATH = SRC_ROOT.parent / "data" / "processed" / "aggregated_dataset.csv"
METRIC_RENAME = {
    "avg_energy": "energy",
    "avg_time": "time",
    "avg_carbon": "carbon",
}
OUTPUT_COLUMNS = ["algorithm", "method", "energy", "time", "carbon", "greenscore"]


def project_root() -> Path:
    return SRC_ROOT.parent


def load_model(model_path: Path | None = None) -> dict[str, Any]:
    model_path = model_path or MODEL_PATH
    return joblib.load(model_path)


def load_reference_data(reference_path: Path | None = None) -> pd.DataFrame:
    reference_path = reference_path or REFERENCE_PATH
    df = pd.read_csv(reference_path).rename(columns=METRIC_RENAME)
    return df[["algorithm", "method", "energy", "time", "carbon"]]


def _validate_inputs(df: pd.DataFrame) -> None:
    required = {"algorithm", "method"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")


def _compute_greenscore(
    predictions: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.Series:
    scores: list[float] = []

    for _, row in predictions.iterrows():
        algorithm = row["algorithm"]
        method = row["method"]
        algo_ref = reference[reference["algorithm"] == algorithm].copy()

        if algo_ref.empty:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        algo_ref.loc[algo_ref["method"] == method, ["energy", "time", "carbon"]] = [
            row["energy"],
            row["time"],
            row["carbon"],
        ]

        normalized = normalize_metrics(algo_ref)
        # method_row = normalized[normalized["method"] == method].iloc[0]

        matched = normalized[
            normalized["method"].astype(str).str.lower()
            == str(method).lower()
        ]

        if matched.empty:
            raise ValueError(
                f"Method '{method}' not found. "
                f"Available methods: {normalized['method'].unique()}"
            )

        method_row = matched.iloc[0]

        score = float(
            calculate_greenscore(
                pd.Series([method_row["norm_energy"]]),
                pd.Series([method_row["norm_carbon"]]),
                pd.Series([method_row["norm_time"]]),
            ).iloc[0]
        )
        scores.append(score)

    return pd.Series(scores, index=predictions.index)


def predict(
    algorithm: str | None = None,
    method: str | None = None,
    inputs: pd.DataFrame | None = None,
    model_path: Path | None = None,
    reference_path: Path | None = None,
) -> pd.DataFrame:
    """Predict energy, time, carbon, and GreenScore for algorithm-method pairs.

    Args:
        algorithm: Benchmark algorithm name (single prediction).
        method: Execution method name (single prediction).
        inputs: Optional DataFrame with ``algorithm`` and ``method`` columns.
        model_path: Path to ``benchmark_imputation.pkl``.
        reference_path: Path to aggregated reference data for GreenScore bounds.

    Returns:
        DataFrame with columns: algorithm, method, energy, time, carbon, greenscore.
    """
    if inputs is None:
        if algorithm is None or method is None:
            raise ValueError("Provide either inputs DataFrame or algorithm and method.")
        inputs = pd.DataFrame([{"algorithm": algorithm, "method": method}])

    _validate_inputs(inputs)

    artifact = load_model(model_path)
    pipeline = artifact["pipeline"]
    reference = load_reference_data(reference_path)

    features = inputs[["algorithm", "method"]]
    predictions = pipeline.predict(features)

    result = features.copy()
    result["energy"] = predictions[:, 0]
    result["time"] = predictions[:, 1]
    result["carbon"] = predictions[:, 2]
    result["greenscore"] = _compute_greenscore(result, reference)

    return result[OUTPUT_COLUMNS]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline 1 benchmark imputation inference")
    parser.add_argument("algorithm", help="Benchmark algorithm name")
    parser.add_argument("method", help="Execution method name")
    args = parser.parse_args()

    output = predict(algorithm=args.algorithm, method=args.method)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
