"""Generate all figures from the saved experiment outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "_result"
FIGURES = ROOT / "_plot_result"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_plots(daily, splits):
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily.index, daily.values, linewidth=0.55, color="#2679a7")
    ax.set(title="Household daily electricity use", xlabel="Date", ylabel="Estimated daily energy (kWh)")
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
    ax.set(title="Consumption classes by chronological split", ylabel="Number of days")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "2_class_distribution.png")

    tuning = pd.read_csv(RESULTS / "tuning_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for weights, group in tuning.groupby("weights"):
        group = group.sort_values("k")
        ax.plot(group["k"], group["validation_macro_f1"], marker="o", label=weights)
    ax.set(title="KNN tuning on validation data", xlabel="k neighbours",
           ylabel="Validation macro F1", xticks=sorted(tuning["k"].unique()))
    ax.legend(title="Weights")
    ax.grid(alpha=0.25)
    _save(fig, "3_knn_tuning.png")

    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(8, 4))
    metrics[["accuracy", "balanced_accuracy", "macro_f1"]].plot.bar(
        ax=ax, rot=0, color=["#2679a7", "#e4a23b", "#2a9d71"]
    )
    ax.set(title="Held-out test comparison", ylabel="Score", ylim=(0, 1))
    ax.legend(["Accuracy", "Balanced accuracy", "Macro F1"])
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "4_model_comparison.png")

    matrix = pd.read_csv(RESULTS / "confusion_tuned.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix.values, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Days")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=matrix.columns,
           yticklabels=matrix.index, xlabel="Predicted class", ylabel="Actual class",
           title="Tuned KNN confusion matrix")
    for row in range(3):
        for col in range(3):
            ax.text(col, row, str(matrix.iloc[row, col]), ha="center", va="center",
                    color="white" if matrix.iloc[row, col] > matrix.values.max() / 2 else "black")
    _save(fig, "5_confusion_matrix.png")
