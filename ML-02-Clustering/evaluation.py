"""Internal clustering metrics and K-Means model comparison."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def compare_k(features: np.ndarray, output: Path, max_k: int = 8):
    scaled = StandardScaler().fit_transform(features)
    limit = min(max_k, len(features) - 1)
    scores = []
    for k in range(2, limit + 1):
        model = KMeans(n_clusters=k, random_state=7, n_init=20).fit(scaled)
        scores.append((k, float(model.inertia_), float(silhouette_score(scaled, model.labels_)),
                       float(davies_bouldin_score(scaled, model.labels_))))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("k", "inertia", "silhouette", "davies_bouldin"))
        writer.writerows(scores)
    return scores
