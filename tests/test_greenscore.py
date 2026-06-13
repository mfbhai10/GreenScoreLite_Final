"""Unit tests for the original GreenScore implementation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from greenscore import (  # noqa: E402
    WEIGHT_CARBON,
    WEIGHT_ENERGY,
    WEIGHT_TIME,
    calculate_greenscore,
    normalize_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "archive_extracted"
METHODS = ["cpython", "ctypes", "cython", "pycompile", "pypy"]


def load_aggregate_long() -> pd.DataFrame:
    energy = pd.read_csv(DATA_ROOT / "aggregate" / "energy_com.csv")
    time = pd.read_csv(DATA_ROOT / "aggregate" / "time_com.csv")
    carbon = pd.read_csv(DATA_ROOT / "aggregate" / "carbon_footprint.csv")

    rows: list[dict[str, object]] = []
    for _, energy_row in energy.iterrows():
        algorithm = energy_row["algorithm"]
        time_row = time.loc[time["algorithm"] == algorithm].iloc[0]
        carbon_row = carbon.loc[carbon["algorithm"] == algorithm].iloc[0]
        for method in METHODS:
            rows.append(
                {
                    "algorithm": algorithm,
                    "method": method,
                    "energy": float(energy_row[method]),
                    "time": float(time_row[method]),
                    "carbon": float(carbon_row[f"{method}_CO2e_g"]),
                }
            )

    return pd.DataFrame(rows)


class TestNormalizeMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = load_aggregate_long()
        cls.normalized = normalize_metrics(cls.raw)

    def test_adds_normalized_columns(self) -> None:
        for metric in ("energy", "time", "carbon"):
            self.assertIn(f"norm_{metric}", self.normalized.columns)

    def test_normalized_values_in_unit_interval(self) -> None:
        for metric in ("energy", "time", "carbon"):
            col = self.normalized[f"norm_{metric}"]
            self.assertGreaterEqual(col.min(), 0.0)
            self.assertLessEqual(col.max(), 1.0)

    def test_matches_reference_energy_normalization(self) -> None:
        reference = pd.read_csv(DATA_ROOT / "analysis" / "energy_nom_score.csv")
        for _, row in reference.iterrows():
            algorithm = row["algorithm"]
            for method in METHODS:
                expected = float(row[method])
                actual = float(
                    self.normalized.loc[
                        (self.normalized["algorithm"] == algorithm)
                        & (self.normalized["method"] == method),
                        "norm_energy",
                    ].iloc[0]
                )
                self.assertAlmostEqual(actual, expected, places=10)

    def test_matches_reference_time_normalization(self) -> None:
        reference = pd.read_csv(DATA_ROOT / "analysis" / "time_nom_score.csv")
        for _, row in reference.iterrows():
            algorithm = row["algorithm"]
            for method in METHODS:
                expected = float(row[method])
                actual = float(
                    self.normalized.loc[
                        (self.normalized["algorithm"] == algorithm)
                        & (self.normalized["method"] == method),
                        "norm_time",
                    ].iloc[0]
                )
                self.assertAlmostEqual(actual, expected, places=10)

    def test_matches_reference_carbon_normalization(self) -> None:
        reference = pd.read_csv(DATA_ROOT / "analysis" / "carbon_nom_score.csv")
        for _, row in reference.iterrows():
            algorithm = row["algorithm"]
            for method in METHODS:
                expected = float(row[f"{method}_CO2e_g"])
                actual = float(
                    self.normalized.loc[
                        (self.normalized["algorithm"] == algorithm)
                        & (self.normalized["method"] == method),
                        "norm_carbon",
                    ].iloc[0]
                )
                self.assertAlmostEqual(actual, expected, places=10)

    def test_equal_values_normalize_to_zero(self) -> None:
        df = pd.DataFrame(
            {
                "algorithm": ["algo_a", "algo_a", "algo_a"],
                "method": ["m1", "m2", "m3"],
                "energy": [100.0, 100.0, 100.0],
                "time": [1.0, 2.0, 3.0],
                "carbon": [0.01, 0.02, 0.03],
            }
        )
        result = normalize_metrics(df)
        self.assertTrue((result["norm_energy"] == 0.0).all())


class TestCalculateGreenscore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.normalized = normalize_metrics(load_aggregate_long())
        cls.greenscore = calculate_greenscore(
            cls.normalized["norm_energy"],
            cls.normalized["norm_carbon"],
            cls.normalized["norm_time"],
        )

    def test_weights_match_original_formula(self) -> None:
        self.assertEqual(WEIGHT_ENERGY, 0.4)
        self.assertEqual(WEIGHT_CARBON, 0.4)
        self.assertEqual(WEIGHT_TIME, 0.2)

    def test_ctypes_example_from_paper(self) -> None:
        """Paper reports ctypes GreenScore ≈ 0.190 from averaged normalized metrics."""
        components = pd.read_csv(
            DATA_ROOT / "analysis" / "green_score_components_means.csv"
        )
        ctypes_row = components.loc[components["method"] == "ctypes"].iloc[0]
        expected = (
            WEIGHT_ENERGY * float(ctypes_row["energy_mean"])
            + WEIGHT_CARBON * float(ctypes_row["carbon_mean"])
            + WEIGHT_TIME * float(ctypes_row["time_mean"])
        )
        self.assertAlmostEqual(expected, 0.190, places=2)

    def test_matches_reference_method_ranking(self) -> None:
        method_means = (
            self.normalized.groupby("method", as_index=False)
            .agg(
                norm_energy=("norm_energy", "mean"),
                norm_carbon=("norm_carbon", "mean"),
                norm_time=("norm_time", "mean"),
            )
        )
        calculated = calculate_greenscore(
            method_means["norm_energy"],
            method_means["norm_carbon"],
            method_means["norm_time"],
        )

        reference = pd.read_csv(DATA_ROOT / "analysis" / "green_score_ranking.csv")
        for method, score in zip(method_means["method"], calculated, strict=True):
            expected = float(reference.loc[reference["method"] == method, "green_score"].iloc[0])
            self.assertAlmostEqual(float(score), expected, places=10)

    def test_matches_reference_per_algorithm_method_scores(self) -> None:
        energy_nom = pd.read_csv(DATA_ROOT / "analysis" / "energy_nom_score.csv")
        time_nom = pd.read_csv(DATA_ROOT / "analysis" / "time_nom_score.csv")
        carbon_nom = pd.read_csv(DATA_ROOT / "analysis" / "carbon_nom_score.csv")

        for i, algorithm in enumerate(energy_nom["algorithm"]):
            for method in METHODS:
                expected = calculate_greenscore(
                    pd.Series([float(energy_nom.iloc[i][method])]),
                    pd.Series([float(carbon_nom.iloc[i][f"{method}_CO2e_g"])]),
                    pd.Series([float(time_nom.iloc[i][method])]),
                ).iloc[0]

                actual = float(
                    self.greenscore.iloc[
                        (self.normalized["algorithm"] == algorithm)
                        & (self.normalized["method"] == method)
                    ].iloc[0]
                )
                self.assertAlmostEqual(actual, expected, places=10)

    def test_lower_score_is_more_sustainable(self) -> None:
        ranking = pd.read_csv(DATA_ROOT / "analysis" / "green_score_ranking.csv")
        sorted_scores = ranking.sort_values("green_score")["green_score"].tolist()
        self.assertEqual(ranking.loc[ranking["method"] == "ctypes", "green_score"].iloc[0], sorted_scores[0])


if __name__ == "__main__":
    unittest.main()
