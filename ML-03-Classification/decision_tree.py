# ML-03-Classification
"""Train the baseline Decision Tree."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

from load_data import BASE_DIR, CSV_DIR
from preprocess import CLASS_NAMES, FEATURES, RANDOM_STATE, load_train_test

PLOT_DIR = BASE_DIR / "result_plot"
MODEL_DIR = BASE_DIR / "model"
BASE_MODEL_FILE = MODEL_DIR / "dt_base.pkl"


def train_decision_tree(X_train, y_train, params=None):
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **(params or {}))
    return model.fit(X_train, y_train)


def save_model_plots(model, name):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    importance = pd.Series(model.feature_importances_, index=FEATURES, name="importance")
    importance.sort_values(ascending=False).to_csv(CSV_DIR / f"{name}_importance.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.sort_values().plot.barh(ax=ax, color="teal")
    ax.set_title(f"{name}: feature importance")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{name}_importance.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(model, feature_names=FEATURES, class_names=[CLASS_NAMES[int(c)] for c in model.classes_],
              filled=True, rounded=True, max_depth=3, fontsize=8, ax=ax)
    ax.set_title(f"{name}: first three levels")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{name}_tree.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _, y_train, _ = load_train_test()
    model = train_decision_tree(X_train, y_train)
    joblib.dump(model, BASE_MODEL_FILE)
    save_model_plots(model, "04_baseline")
    print("Baseline depth:", model.get_depth(), "Leaves:", model.get_n_leaves())


if __name__ == "__main__":
    main()
