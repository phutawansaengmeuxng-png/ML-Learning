"""Compare K-Means cluster counts and save internal evaluation metrics."""
from pathlib import Path
import csv

import numpy as np

from evaluation import compare_k


def main():
    feature_path = Path("results/bandpower_features.csv")
    if not feature_path.exists():
        raise FileNotFoundError("Run k_mean.py first to create results/bandpower_features.csv")
    with feature_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = [name for name in (reader.fieldnames or []) if name not in {"epoch_index", "cluster"}]
        rows = list(reader)
    features = np.asarray([[float(row[name]) for name in fields] for row in rows])
    result = compare_k(features, Path("results/elbow_result.csv"))
    print("k | inertia | silhouette | Davies-Bouldin")
    for k, inertia, silhouette, db in result:
        print(f"{k} | {inertia:.3f} | {silhouette:.3f} | {db:.3f}")


if __name__ == "__main__":
    main()
