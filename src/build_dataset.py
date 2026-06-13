"""Clean raw benchmark data and build master and aggregated datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_loader import (
    CARBON_FACTOR,
    EXPECTED_ROWS,
    METHODS,
    build_master_dataset,
    dataset_root,
    derive_carbon,
    project_root,
)

MASTER_COLUMNS = ["algorithm", "method", "run", "energy", "time", "carbon"]
AGGREGATED_COLUMNS = [
    "algorithm",
    "method",
    "avg_energy",
    "avg_time",
    "avg_carbon",
    "greenscore",
]
EXPECTED_AGGREGATED_ROWS = 75

GREENSCORE_WEIGHTS = {
    "energy": 0.4,
    "carbon": 0.4,
    "time": 0.2,
}


def clean_master_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean run-level data: types, validity, duplicates, and missing values."""
    cleaned = df.copy()

    cleaned["algorithm"] = cleaned["algorithm"].astype(str).str.strip()
    cleaned["method"] = cleaned["method"].astype(str).str.strip().str.lower()
    cleaned["run"] = pd.to_numeric(cleaned["run"], errors="coerce")
    cleaned["energy"] = pd.to_numeric(cleaned["energy"], errors="coerce")
    cleaned["time"] = pd.to_numeric(cleaned["time"], errors="coerce")
    cleaned["carbon"] = pd.to_numeric(cleaned["carbon"], errors="coerce")

    cleaned = cleaned.dropna(subset=["algorithm", "method", "run", "energy", "time"])
    cleaned["run"] = cleaned["run"].astype(int)
    cleaned = cleaned[cleaned["method"].isin(METHODS)]
    cleaned = cleaned[cleaned["run"].between(1, 50)]
    cleaned = cleaned[(cleaned["energy"] >= 0) & (cleaned["time"] >= 0)]

    cleaned = cleaned.drop_duplicates(subset=["algorithm", "method", "run"], keep="first")
    cleaned["carbon"] = derive_carbon(cleaned["energy"])

    cleaned = cleaned[MASTER_COLUMNS]
    cleaned = cleaned.sort_values(["method", "algorithm", "run"]).reset_index(drop=True)
    return cleaned


def minmax_normalize(series: pd.Series) -> pd.Series:
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)


def compute_greenscore(df: pd.DataFrame) -> pd.Series:
    """Compute per-algorithm GreenScore from avg_energy, avg_time, avg_carbon."""
    norm_energy = df.groupby("algorithm")["avg_energy"].transform(minmax_normalize)
    norm_time = df.groupby("algorithm")["avg_time"].transform(minmax_normalize)
    norm_carbon = df.groupby("algorithm")["avg_carbon"].transform(minmax_normalize)

    return (
        GREENSCORE_WEIGHTS["energy"] * norm_energy
        + GREENSCORE_WEIGHTS["carbon"] * norm_carbon
        + GREENSCORE_WEIGHTS["time"] * norm_time
    )


def build_aggregated_dataset(master: pd.DataFrame) -> pd.DataFrame:
    """Aggregate run-level metrics and compute GreenScore per algorithm-method pair."""
    aggregated = (
        master.groupby(["algorithm", "method"], as_index=False)
        .agg(
            avg_energy=("energy", "mean"),
            avg_time=("time", "mean"),
            avg_carbon=("carbon", "mean"),
        )
        .sort_values(["method", "algorithm"])
        .reset_index(drop=True)
    )

    aggregated["greenscore"] = compute_greenscore(aggregated)
    aggregated = aggregated[AGGREGATED_COLUMNS]

    if len(aggregated) != EXPECTED_AGGREGATED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_AGGREGATED_ROWS} aggregated rows, "
            f"built {len(aggregated)} rows"
        )

    return aggregated


def build_datasets(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_master = build_master_dataset(root)
    master = clean_master_dataset(raw_master)

    if len(master) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} master rows after cleaning, got {len(master)}"
        )

    aggregated = build_aggregated_dataset(master)
    return master, aggregated


def save_datasets(
    processed_dir: Path | None = None,
    root: Path | None = None,
) -> tuple[Path, Path]:
    processed_dir = processed_dir or project_root() / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    master, aggregated = build_datasets(root)

    master_path = processed_dir / "master_dataset.csv"
    aggregated_path = processed_dir / "aggregated_dataset.csv"

    master.to_csv(master_path, index=False)
    aggregated.to_csv(aggregated_path, index=False)

    return master_path, aggregated_path


def main() -> None:
    root = dataset_root()
    master_path, aggregated_path = save_datasets(root=root)

    master = pd.read_csv(master_path)
    aggregated = pd.read_csv(aggregated_path)

    print(f"Saved {len(master)} rows to {master_path}")
    print(f"Saved {len(aggregated)} rows to {aggregated_path}")
    print(f"Algorithms: {master['algorithm'].nunique()}")
    print(f"Methods: {master['method'].nunique()}")
    print(f"Missing values (master): {master.isna().sum().sum()}")
    print(f"Duplicates (master): {master.duplicated(subset=['algorithm', 'method', 'run']).sum()}")
    print("\nMaster sample:")
    print(master.head())
    print("\nAggregated sample:")
    print(aggregated.head())


if __name__ == "__main__":
    main()
