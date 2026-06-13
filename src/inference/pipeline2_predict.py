"""Pipeline 2 inference: predict GreenScore from energy, time, and carbon."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "greenscore_predictor.pkl"
FEATURE_COLUMNS = ["energy", "time", "carbon"]
OUTPUT_COLUMNS = ["energy", "time", "carbon", "greenscore"]


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def load_model(model_path: Path | None = None) -> dict[str, Any]:
    model_path = model_path or MODEL_PATH
    return joblib.load(model_path)


def _validate_inputs(df: pd.DataFrame) -> None:
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")


def predict(
    energy: float | None = None,
    time: float | None = None,
    carbon: float | None = None,
    inputs: pd.DataFrame | None = None,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Predict GreenScore from energy, time, and carbon values.

    Args:
        energy: Energy consumption in μJ (single prediction).
        time: Execution time in seconds (single prediction).
        carbon: Carbon footprint in gCO₂eq (single prediction).
        inputs: Optional DataFrame with energy, time, carbon columns.
        model_path: Path to ``greenscore_predictor.pkl``.

    Returns:
        DataFrame with columns: energy, time, carbon, greenscore.
    """
    if inputs is None:
        if energy is None or time is None or carbon is None:
            raise ValueError("Provide either inputs DataFrame or energy, time, and carbon.")
        inputs = pd.DataFrame([{"energy": energy, "time": time, "carbon": carbon}])

    _validate_inputs(inputs)

    artifact = load_model(model_path)
    pipeline = artifact["pipeline"]

    features = inputs[FEATURE_COLUMNS]
    predictions = pipeline.predict(features)

    result = features.copy()
    result["greenscore"] = predictions
    return result[OUTPUT_COLUMNS]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline 2 GreenScore prediction inference")
    parser.add_argument("energy", type=float, help="Energy consumption (μJ)")
    parser.add_argument("time", type=float, help="Execution time (seconds)")
    parser.add_argument("carbon", type=float, help="Carbon footprint (gCO₂eq)")
    args = parser.parse_args()

    output = predict(energy=args.energy, time=args.time, carbon=args.carbon)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
