"""Evaluate the baseline and tuned trees on the held-out time period."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

from decision_tree import BASE_MODEL_FILE, PLOT_DIR
from fine_tune import BEST_MODEL_FILE
from load_data import CSV_DIR
from preprocess import CLASS_NAMES, load_train_test


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    _, X_test, _, y_test = load_train_test()
    rows = []
    for name, path in [("baseline", BASE_MODEL_FILE), ("tuned", BEST_MODEL_FILE)]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run run_proj.py first.")
        model = joblib.load(path)
        pred = model.predict(X_test)
        rows.append({
            "model": name, "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "precision_macro": precision_score(y_test, pred, labels=[0, 1, 2], average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, pred, labels=[0, 1, 2], average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, pred, labels=[0, 1, 2], average="macro", zero_division=0),
            "depth": model.get_depth(), "leaves": model.get_n_leaves(),
        })
        report = classification_report(y_test, pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(CSV_DIR / f"06_report_{name}.csv")
        pd.DataFrame({"actual": y_test, "predicted": pred}, index=y_test.index).to_csv(
            CSV_DIR / f"06_predictions_{name}.csv")
        cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(CSV_DIR / f"06_confusion_{name}.csv")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion matrix: {name}")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.55 else "black")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"06_confusion_{name}.png", dpi=140)
        plt.close(fig)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(CSV_DIR / "06_compare_models.csv", index=False)
    ax = comparison.set_index("model")[["accuracy", "balanced_accuracy", "f1_macro"]].T.plot.bar(
        ylim=(0, 1), figsize=(8, 5))
    ax.set_title("Held-out test performance")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=0)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "06_compare_models.png", dpi=140)
    plt.close(fig)
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
