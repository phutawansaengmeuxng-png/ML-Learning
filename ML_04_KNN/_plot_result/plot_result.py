"""Create three clear figures from the KNN experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "_evaluation"
FIGURES = ROOT / "_plot_result"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_plots(daily, splits):
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(daily.index, daily.values, linewidth=0.8, color="#2679a7")
    ax.set(title="Daily household electricity consumption", xlabel="Date", ylabel="Consumption (kWh)")
    ax.grid(alpha=0.25)
    _save(fig, "1_daily_consumption.png")

    counts = []
    names = []
    for split, data in splits.items():
        names.append(split.title())
        counts.append(data["label"].value_counts().reindex([0, 1, 2], fill_value=0).to_numpy())
    fig, ax = plt.subplots(figsize=(7, 4))
    pd.DataFrame(counts, index=names, columns=["Low", "Medium", "High"]).plot.bar(
        ax=ax, rot=0, color=["#377eb8", "#f0a43c", "#2a9d71"]
    )
    ax.set(title="Daily consumption classes", ylabel="Number of days")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "2_class_distribution.png")

    metrics = pd.read_csv(EVALUATION / "metrics.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(8, 4))
    metrics[["accuracy", "balanced_accuracy", "macro_f1"]].plot.bar(
        ax=ax, rot=0, color=["#2679a7", "#e4a23b", "#2a9d71"]
    )
    ax.set(title="KNN performance on test data", ylabel="Score", ylim=(0, 1))
    ax.legend(["Accuracy", "Balanced accuracy", "Macro F1"])
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "3_model_comparison.png")
