"""Load raw benchmark CSVs and build the master dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

METHODS = ("cpython", "ctypes", "cython", "pycompile", "pypy")
CARBON_FACTOR = 0.000475  # gCO2eq per joule
EXPECTED_RUNS = 50
EXPECTED_ROWS = 3750


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def dataset_root(raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or project_root() / "data" / "raw"
    extracted = raw_dir / "archive_extracted"
    if extracted.is_dir():
        return extracted

    archive = raw_dir / "archive.zip"
    if not archive.is_file():
        raise FileNotFoundError(
            f"Dataset not found. Expected {extracted} or {archive}."
        )

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extracted)
    return extracted


def load_canonical_algorithms(root: Path) -> list[str]:
    path = root / "aggregate" / "energy_com.csv"
    df = pd.read_csv(path)
    return df["algorithm"].tolist()


def parse_algorithm(stem: str, method: str) -> str:
    suffix = f"_{method}"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    for known_method in METHODS:
        alt_suffix = f"_{known_method}"
        if stem.endswith(alt_suffix):
            return stem[: -len(alt_suffix)]
    return stem


def _normalize_runs(df: pd.DataFrame, run_col: str = "run") -> pd.DataFrame:
    df = df.copy()
    df[run_col] = pd.to_numeric(df[run_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=[run_col])
    df[run_col] = df[run_col].astype(int)
    df = df[df[run_col].between(1, EXPECTED_RUNS)]
    df = df.drop_duplicates(subset=[run_col], keep="first")
    return df.sort_values(run_col).reset_index(drop=True)


def load_energy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_runs(df)
    df = df.rename(columns={"package (uJ)": "energy"})
    return df[["run", "energy"]]


def load_time_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_runs(df)
    df = df.rename(columns={"execution_time (s)": "time"})
    return df[["run", "time"]]


def find_time_file(time_dir: Path, algorithm: str, method: str) -> Path | None:
    expected = time_dir / f"{algorithm}_{method}.csv"
    if expected.is_file():
        return expected

    matches = sorted(time_dir.glob(f"{algorithm}_*.csv"))
    matches = [p for p in matches if p.name != "time_avg.csv"]
    if len(matches) == 1:
        return matches[0]
    if matches:
        return matches[0]
    return None


def discover_benchmark_pairs(root: Path) -> list[tuple[str, str, Path, Path]]:
    pairs: list[tuple[str, str, Path, Path]] = []

    for method in METHODS:
        energy_dir = root / method / "energy"
        if not energy_dir.is_dir():
            raise FileNotFoundError(f"Missing energy directory: {energy_dir}")

        time_dir = root / method / "time"
        if not time_dir.is_dir():
            raise FileNotFoundError(f"Missing time directory: {time_dir}")

        for energy_path in sorted(energy_dir.glob("*.csv")):
            if energy_path.name == "energy_avg.csv":
                continue

            algorithm = parse_algorithm(energy_path.stem, method)
            time_path = find_time_file(time_dir, algorithm, method)
            if time_path is None:
                raise FileNotFoundError(
                    f"No time file found for {method}/{algorithm}"
                )
            pairs.append((algorithm, method, energy_path, time_path))

    return pairs


def derive_carbon(energy_uj: pd.Series) -> pd.Series:
    energy_j = energy_uj / 1_000_000
    return energy_j * CARBON_FACTOR


def build_master_dataset(root: Path | None = None) -> pd.DataFrame:
    root = root or dataset_root()
    pairs = discover_benchmark_pairs(root)

    frames: list[pd.DataFrame] = []
    for algorithm, method, energy_path, time_path in pairs:
        energy_df = load_energy_csv(energy_path)
        time_df = load_time_csv(time_path)

        merged = energy_df.merge(time_df, on="run", how="inner")
        if len(merged) != EXPECTED_RUNS:
            raise ValueError(
                f"{method}/{algorithm}: expected {EXPECTED_RUNS} runs, "
                f"got {len(merged)} ({energy_path.name}, {time_path.name})"
            )

        merged["algorithm"] = algorithm
        merged["method"] = method
        merged["carbon"] = derive_carbon(merged["energy"])
        frames.append(merged)

    master = pd.concat(frames, ignore_index=True)
    master = master[["algorithm", "method", "run", "energy", "time", "carbon"]]
    master = master.sort_values(["method", "algorithm", "run"]).reset_index(drop=True)

    if len(master) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, built {len(master)} rows"
        )

    return master


def save_master_dataset(
    output_path: Path | None = None,
    root: Path | None = None,
) -> Path:
    output_path = output_path or project_root() / "data" / "processed" / "master_dataset.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    master = build_master_dataset(root)
    master.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    output = save_master_dataset()
    master = pd.read_csv(output)
    print(f"Saved {len(master)} rows to {output}")
    print(f"Algorithms: {master['algorithm'].nunique()}")
    print(f"Methods: {master['method'].nunique()}")
    print(master.head())


if __name__ == "__main__":
    main()
