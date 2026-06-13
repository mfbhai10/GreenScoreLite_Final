"""Generate publication-quality evaluation figures for GreenScoreLite."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
PIPELINE1_RESULTS = PROJECT_ROOT / "reports" / "pipeline1_results.json"
PIPELINE2_RESULTS = PROJECT_ROOT / "reports" / "pipeline2_results.json"
PIPELINE1_MODEL = PROJECT_ROOT / "models" / "benchmark_imputation.pkl"
PIPELINE2_MODEL = PROJECT_ROOT / "models" / "greenscore_predictor.pkl"

PALETTE = sns.color_palette("colorblind")
PIPELINE_COLORS = {"Pipeline 1": PALETTE[0], "Pipeline 2": PALETTE[1]}
BEST_COLOR = PALETTE[2]

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_results(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def results_to_dataframe(results: dict, pipeline: str, split: str = "test") -> pd.DataFrame:
    rows = []
    for model_name, model_results in results["models"].items():
        metrics = model_results[split]
        if split == "test" and "mean" in metrics:
            metrics = metrics["mean"]
        rows.append(
            {
                "pipeline": pipeline,
                "model": model_name,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "best": model_name == results["best_model"],
            }
        )
    return pd.DataFrame(rows)


def _highlight_best(ax: plt.Axes, df: pd.DataFrame, metric: str) -> None:
    for idx, row in df.iterrows():
        color = BEST_COLOR if row["best"] else PALETTE[0]
        edge = "black" if row["best"] else "none"
        lw = 1.2 if row["best"] else 0
        ax.bar(idx, row[metric], color=color, edgecolor=edge, linewidth=lw)


def plot_metric_comparison(
    p1_df: pd.DataFrame,
    p2_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
    log_scale_p1: bool = False,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle(f"{metric} Comparison Across Models", fontsize=14, fontweight="bold", y=1.02)

    datasets = [
        (p1_df, "Pipeline 1: Benchmark Imputation", axes[0], log_scale_p1),
        (p2_df, "Pipeline 2: GreenScore Prediction", axes[1], False),
    ]

    for df, title, ax, use_log in datasets:
        ordered = df.sort_values(metric, ascending=metric != "r2")
        x = np.arange(len(ordered))
        colors = [BEST_COLOR if b else PALETTE[0] for b in ordered["best"]]
        bars = ax.bar(x, ordered[metric], color=colors, width=0.65, edgecolor="white", linewidth=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(ordered["model"], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        if use_log:
            ax.set_yscale("log")
        if metric == "r2":
            ax.set_ylim(min(-1.2, ordered[metric].min() - 0.1), 1.05)
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        for bar, value in zip(bars, ordered[metric]):
            label = f"{value:.3f}" if metric == "r2" else f"{value:.2e}" if use_log else f"{value:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0 if metric == "r2" else 90,
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE[0]),
        plt.Rectangle((0, 0), 1, 1, facecolor=BEST_COLOR, edgecolor="black", linewidth=1.2),
    ]
    fig.legend(handles, ["Candidate model", "Selected best model"], loc="upper center", ncol=2, frameon=False)

    plt.tight_layout()
    output = FIGURES_DIR / filename
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_model_comparison_overview(p1_df: pd.DataFrame, p2_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    p1 = p1_df.copy()
    p2 = p2_df.copy()
    p1["label"] = "P1: " + p1["model"]
    p2["label"] = "P2: " + p2["model"]
    combined = pd.concat([p1, p2], ignore_index=True)
    combined = combined.sort_values("r2", ascending=True)

    colors = [
        PIPELINE_COLORS["Pipeline 1"] if row["pipeline"] == "Pipeline 1" else PIPELINE_COLORS["Pipeline 2"]
        for _, row in combined.iterrows()
    ]
    edges = ["black" if row["best"] else "none" for _, row in combined.iterrows()]
    linewidths = [1.2 if row["best"] else 0 for _, row in combined.iterrows()]

    y = np.arange(len(combined))
    ax.barh(y, combined["r2"], color=colors, edgecolor=edges, linewidth=linewidths, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(combined["label"])
    ax.set_xlabel("Test R²")
    ax.set_title("Model Comparison: Test R² Across All Pipelines", fontweight="bold")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlim(min(-1.2, combined["r2"].min() - 0.1), 1.05)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=PIPELINE_COLORS["Pipeline 1"]),
        plt.Rectangle((0, 0), 1, 1, facecolor=PIPELINE_COLORS["Pipeline 2"]),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=1.2),
    ]
    ax.legend(legend_handles, ["Pipeline 1", "Pipeline 2", "Best model"], loc="lower right", frameon=True)

    plt.tight_layout()
    output = FIGURES_DIR / "model_comparison.png"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _parse_ohe_feature_names(feature_names: np.ndarray) -> pd.DataFrame:
    rows = []
    for name in feature_names:
        if name.startswith("categorical__algorithm_"):
            rows.append({"feature": name, "group": "algorithm", "label": name.split("categorical__algorithm_")[1]})
        elif name.startswith("categorical__method_"):
            rows.append({"feature": name, "group": "method", "label": name.split("categorical__method_")[1]})
        else:
            rows.append({"feature": name, "group": "other", "label": name})
    return pd.DataFrame(rows)


def extract_pipeline1_importance(model_path: Path = PIPELINE1_MODEL) -> pd.DataFrame:
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()
    importances = np.mean(
        [est.feature_importances_ for est in regressor.estimators_],
        axis=0,
    )

    meta = _parse_ohe_feature_names(feature_names)
    meta["importance"] = importances
    return meta


def extract_pipeline2_importance(model_path: Path = PIPELINE2_MODEL) -> pd.DataFrame:
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    regressor = pipeline.named_steps["regressor"]
    features = artifact["features"]

    if hasattr(regressor, "feature_importances_"):
        values = regressor.feature_importances_
        label = "Feature importance"
    elif hasattr(regressor, "coef_"):
        values = np.abs(regressor.coef_)
        label = "|Coefficient|"
    else:
        raise TypeError(f"Unsupported regressor type: {type(regressor)}")

    return pd.DataFrame(
        {"feature": features, "label": features, "importance": values, "metric": label}
    )


def plot_feature_importance(
    df: pd.DataFrame,
    title: str,
    filename: str,
    label_col: str = "label",
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = df.sort_values("importance", ascending=True)
    ax.barh(ordered[label_col], ordered["importance"], color=PALETTE[3], height=0.6)
    ax.set_xlabel("Importance")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    output = FIGURES_DIR / filename
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_pipeline1_feature_importance(importance_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        "Pipeline 1 Feature Importance (RandomForest, averaged across targets)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    for ax, group, title in zip(
        axes,
        ["algorithm", "method"],
        ["Algorithm Features", "Execution Method Features"],
        strict=True,
    ):
        subset = importance_df[importance_df["group"] == group].sort_values("importance", ascending=True)
        ax.barh(subset["label"], subset["importance"], color=PALETTE[4], height=0.65)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean feature importance")

    plt.tight_layout()
    output = FIGURES_DIR / "feature_importance_pipeline1.png"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_pipeline2_feature_importance(importance_df: pd.DataFrame) -> Path:
    metric_label = importance_df["metric"].iloc[0]
    title = f"Pipeline 2 Feature Importance (ElasticNet — {metric_label})"
    return plot_feature_importance(importance_df, title, "feature_importance_pipeline2.png")


def generate_all_figures() -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    p1_results = load_results(PIPELINE1_RESULTS)
    p2_results = load_results(PIPELINE2_RESULTS)
    p1_df = results_to_dataframe(p1_results, "Pipeline 1")
    p2_df = results_to_dataframe(p2_results, "Pipeline 2")

    outputs = [
        plot_model_comparison_overview(p1_df, p2_df),
        plot_metric_comparison(p1_df, p2_df, "mae", "Mean absolute error (test)", "mae_comparison.png", log_scale_p1=True),
        plot_metric_comparison(p1_df, p2_df, "rmse", "Root mean squared error (test)", "rmse_comparison.png", log_scale_p1=True),
        plot_metric_comparison(p1_df, p2_df, "r2", "R² (test)", "r2_comparison.png", log_scale_p1=False),
        plot_pipeline1_feature_importance(extract_pipeline1_importance()),
        plot_pipeline2_feature_importance(extract_pipeline2_importance()),
    ]
    return outputs


def main() -> None:
    outputs = generate_all_figures()
    print("Saved figures:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
