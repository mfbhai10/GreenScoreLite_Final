"""Original GreenScore calculation from the Python Under the Microscope study.

Reference:
    GreenScore = α·Energy_norm + β·Carbon_norm + γ·Time_norm
    α = 0.4, β = 0.4, γ = 0.2

Normalization (per algorithm, across execution methods):
    Normalized = (x - min) / (max - min)

Lower GreenScore indicates better sustainability.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

WEIGHT_ENERGY = 0.4
WEIGHT_CARBON = 0.4
WEIGHT_TIME = 0.2

DEFAULT_METRICS: tuple[str, ...] = ("energy", "time", "carbon")


def _minmax_normalize(series: pd.Series) -> pd.Series:
    """Min-max scale a series; equal values map to 0.0 (best)."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index, dtype=float)
    return (series - min_val) / (max_val - min_val)


def normalize_metrics(
    df: pd.DataFrame,
    metrics: Sequence[str] = DEFAULT_METRICS,
    group_col: str = "algorithm",
) -> pd.DataFrame:
    """Normalize energy, time, and carbon within each algorithm group.

    Each metric is min-max scaled across execution methods for the same
    algorithm. A normalized value of 0.0 is best (lowest raw value) and
    1.0 is worst (highest raw value).

    Args:
        df: DataFrame containing ``group_col`` and raw metric columns.
        metrics: Metric column names to normalize.
        group_col: Column used to group rows for per-algorithm scaling.

    Returns:
        Copy of ``df`` with ``norm_{metric}`` columns added.
    """
    if group_col not in df.columns:
        raise KeyError(f"Missing grouping column: {group_col}")

    normalized = df.copy()
    for metric in metrics:
        if metric not in normalized.columns:
            raise KeyError(f"Missing metric column: {metric}")
        norm_col = f"norm_{metric}"
        normalized[norm_col] = normalized.groupby(group_col, sort=False)[metric].transform(
            _minmax_normalize
        )

    return normalized


def calculate_greenscore(
    energy_norm: pd.Series,
    carbon_norm: pd.Series,
    time_norm: pd.Series,
) -> pd.Series:
    """Calculate GreenScore from normalized energy, carbon, and time.

    Args:
        energy_norm: Normalized energy values.
        carbon_norm: Normalized carbon values.
        time_norm: Normalized time values.

    Returns:
        GreenScore values (lower is more sustainable).
    """
    return (
        WEIGHT_ENERGY * energy_norm
        + WEIGHT_CARBON * carbon_norm
        + WEIGHT_TIME * time_norm
    )
