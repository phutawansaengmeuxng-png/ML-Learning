# ML-03-Classification
"""Select Decision Tree parameters using time-ordered cross-validation."""
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from decision_tree import MODEL_DIR, PLOT_DIR, save_model_plots
from load_data import CSV_DIR
from preprocess import RANDOM_STATE, load_train_test

BEST_MODEL_FILE = MODEL_DIR / "dt_best.pkl"
PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [4, 8, 12],
    "min_samples_leaf": [10, 50, 200],
}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _, y_train, _ = load_train_test()
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE), PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=3, gap=1), scoring="f1_macro", n_jobs=1
    )
    search.fit(X_train, y_train)
    scores = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    scores.to_csv(CSV_DIR / "05_grid_search.csv", index=False)
    pd.DataFrame([{**search.best_params_, "cv_macro_f1": search.best_score_}]).to_csv(
        CSV_DIR / "05_best_params.csv", index=False)
    joblib.dump(search.best_estimator_, BEST_MODEL_FILE)
    save_model_plots(search.best_estimator_, "05_tuned")
    top = scores.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top["params"].astype(str), top["mean_test_score"], color="seagreen")
    ax.set_xlabel("Mean validation macro F1")
    ax.set_title("Top parameter sets")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "05_top_params.png", dpi=140)
    plt.close(fig)
    print("Best parameters:", search.best_params_, "CV macro F1:", round(search.best_score_, 4))


if __name__ == "__main__":
    main()
