"""Generate figures from the Kaggle EEG clustering outputs (does not run on import)."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from eeg_clustering import load_kaggle_csv

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray")


def load_feature_output(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames or []
    feature_columns = [name for name in fields if name not in {"epoch_index", "cluster"}]
    if not rows or not feature_columns:
        raise ValueError(f"No feature rows found in {path}. Run eeg_clustering.py first.")
    x = np.asarray([[float(row[name]) for name in feature_columns] for row in rows])
    epoch_ids = np.asarray([int(float(row["epoch_index"])) for row in rows])
    labels = np.asarray([int(float(row["cluster"])) for row in rows])
    return x, epoch_ids, labels, feature_columns


def save_raw_signal(raw_path: Path, output_dir: Path, sfreq: float, baseline_seconds: float,
                    window_seconds: float) -> None:
    eeg, _, channels, _, _ = load_kaggle_csv(raw_path, sfreq, window_seconds, baseline_seconds)
    picks = [name for name in ("Fp1", "Cz", "Pz", "O2") if name in channels]
    if not picks:
        picks = channels[:4]
    t = np.arange(eeg.shape[-1]) / sfreq
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 8), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], picks):
        ax.plot(t, eeg[0, channels.index(name)], linewidth=0.65, color="tab:blue")
        ax.set_title(f"{name} | first stimulus epoch", fontsize=10)
        ax.set_ylabel("Amplitude\n(dataset units)")
        ax.grid(True, alpha=0.25)
    axes[-1, 0].set_xlabel("Time from stimulus start (s)")
    fig.suptitle("Kaggle EEG: example raw signal after baseline removal")
    fig.tight_layout()
    fig.savefig(output_dir / "1_raw_signal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_boxplot(x: np.ndarray, labels: np.ndarray, columns: list[str], output_dir: Path) -> None:
    # Average log-relative band power over electrodes for each epoch.
    data = {}
    for band in BANDS:
        indices = [i for i, name in enumerate(columns) if name.endswith("_" + band)]
        if indices:
            data[band] = x[:, indices].mean(axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (band, values) in zip(axes.flat, data.items()):
        groups = [values[labels == c] for c in sorted(np.unique(labels))]
        cluster_names = [f"Cluster {c}" for c in sorted(np.unique(labels))]
        ax.boxplot(groups, tick_labels=cluster_names)
        ax.set_title(f"Mean log relative {band} power")
        ax.set_ylabel("Log relative power")
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=0.25)
    axes.flat[-1].axis("off")
    fig.suptitle("EEG feature distributions by K-Means cluster (k=3)")
    fig.tight_layout()
    fig.savefig(output_dir / "2_feature_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_elbow(x: np.ndarray, output_dir: Path) -> dict[int, tuple[float, float]]:
    scaled = StandardScaler().fit_transform(x)
    max_k = min(8, len(x) - 1)
    if max_k < 2:
        raise ValueError("At least three epochs are required for the elbow plot")
    scores = {}
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=7, n_init=20).fit(scaled)
        silhouette = float(silhouette_score(scaled, model.labels_))
        scores[k] = (float(model.inertia_), silhouette)
    with (output_dir / "elbow_result.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("k", "inertia", "silhouette"))
        writer.writerows((k, *scores[k]) for k in scores)
    fig, left = plt.subplots(figsize=(8, 5))
    ks = list(scores)
    line1 = left.plot(ks, [scores[k][0] for k in ks], "o-", color="tab:blue", label="Inertia (WCSS)")
    left.set_xlabel("Number of clusters (k)")
    left.set_ylabel("Inertia (WCSS)", color="tab:blue")
    right = left.twinx()
    line2 = right.plot(ks, [scores[k][1] for k in ks], "s--", color="tab:red", label="Silhouette")
    right.set_ylabel("Silhouette score", color="tab:red")
    left.set_xticks(ks)
    left.set_title("K-Means model selection on Kaggle EEG sample")
    left.legend(line1 + line2, [line.get_label() for line in line1 + line2], loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "3_elbow.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return scores


def save_cluster_pca(x: np.ndarray, epoch_ids: np.ndarray, output_dir: Path) -> None:
    scaled = StandardScaler().fit_transform(x)
    xy = PCA(n_components=2, random_state=7).fit_transform(scaled)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, k in zip(axes, (2, 3)):
        labels = KMeans(n_clusters=k, random_state=7, n_init=20).fit_predict(scaled)
        silhouette = silhouette_score(scaled, labels)
        for cluster in sorted(np.unique(labels)):
            mask = labels == cluster
            ax.scatter(xy[mask, 0], xy[mask, 1], s=38, color=COLORS[cluster], label=f"Cluster {cluster}")
            for px, py, epoch in zip(xy[mask, 0], xy[mask, 1], epoch_ids[mask]):
                ax.annotate(str(epoch + 1), (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set_title(f"K-Means result (k={k}, silhouette={silhouette:.3f})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    fig.suptitle("PCA projection colored by K-Means cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "4_cluster_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/features_raw.csv"))
    parser.add_argument("--features", type=Path, default=Path("outputs/bandpower_features.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures/kaggle"))
    parser.add_argument("--sfreq", type=float, default=128.0)
    parser.add_argument("--baseline-seconds", type=float, default=3.0)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    x, epoch_ids, clusters, columns = load_feature_output(args.features)
    save_raw_signal(args.input, args.output, args.sfreq, args.baseline_seconds, args.window_seconds)
    save_feature_boxplot(x, clusters, columns, args.output)
    scores = save_elbow(x, args.output)
    save_cluster_pca(x, epoch_ids, args.output)
    print(f"Saved 4 figures to {args.output}; best silhouette among tested k: {max(scores, key=lambda k: scores[k][1])}")


if __name__ == "__main__":
    main()

