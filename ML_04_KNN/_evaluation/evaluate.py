"""Evaluate KNN models and save aggregate metrics and confusion matrices."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from _code.preprocess import CLASS_NAMES, FEATURES


def evaluate_models(splits, baseline, tuned, params, tuning):
    root = Path(__file__).resolve().parents[1]
    output = root / "_evaluation"
    output.mkdir(exist_ok=True)
    training = pd.concat([splits["train"], splits["validation"]])
    test = splits["test"]
    majority = DummyClassifier(strategy="most_frequent").fit(training[FEATURES], training["label"])
    models = {"Majority baseline": majority, "KNN (k=5)": baseline, "Tuned KNN": tuned}
    metric_rows = []
    for name, model in models.items():
        predicted = model.predict(test[FEATURES])
        metric_rows.append({
            "model": name,
            "accuracy": accuracy_score(test["label"], predicted),
            "balanced_accuracy": balanced_accuracy_score(test["label"], predicted),
            "macro_precision": precision_score(test["label"], predicted, labels=[0, 1, 2],
                                                average="macro", zero_division=0),
            "macro_recall": recall_score(test["label"], predicted, labels=[0, 1, 2],
                                          average="macro", zero_division=0),
            "macro_f1": f1_score(test["label"], predicted, labels=[0, 1, 2],
                                 average="macro", zero_division=0),
        })
        label = {"Majority baseline": "majority", "KNN (k=5)": "baseline", "Tuned KNN": "tuned"}[name]
        matrix = confusion_matrix(test["label"], predicted, labels=[0, 1, 2])
        pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            output / f"confusion_{label}.csv", index_label="actual"
        )
        report = classification_report(test["label"], predicted, labels=[0, 1, 2],
                                       target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(output / f"report_{label}.csv")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    tuning.to_csv(output / "tuning_results.csv", index=False)
    (root / "_result").mkdir(exist_ok=True)
    joblib.dump({"model": tuned, "features": FEATURES, "params": params},
                root / "_result" / "knn_model.joblib")
    (output / "best_parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return metrics


def write_evaluation_details(splits, summary, scores, params):
    """Write small, readable CSV tables similar to a lab evaluation folder."""
    output = Path(__file__).resolve().parent
    split_rows = []
    class_rows = []
    for name, data in splits.items():
        split_rows.append({
            "split": name,
            "start_date": str(data.index.min().date()),
            "end_date": str(data.index.max().date()),
            "days": int(len(data)),
        })
        counts = data["label"].value_counts().reindex([0, 1, 2], fill_value=0)
        for label, count in counts.items():
            class_rows.append({"split": name, "class": CLASS_NAMES[int(label)], "count": int(count)})
    pd.DataFrame(split_rows).to_csv(output / "data_splits.csv", index=False)
    pd.DataFrame(class_rows).to_csv(output / "class_distribution.csv", index=False)
    pd.DataFrame([
        {"first_date": summary["first_date"], "last_date": summary["last_date"],
         "source_days": summary["source_rows"], "examples_after_lookback": summary["usable_examples"],
         "missing_calendar_days": summary["missing_calendar_days"]}
    ]).to_csv(output / "data_quality.csv", index=False)
    best = scores.sort_values("macro_f1", ascending=False).iloc[0]
    pd.DataFrame([{
        "selected_k": params["k"], "weights": params["weights"],
        "test_accuracy_tuned": float(scores.loc[scores["model"] == "Tuned KNN", "accuracy"].iloc[0]),
        "test_macro_f1_tuned": float(scores.loc[scores["model"] == "Tuned KNN", "macro_f1"].iloc[0]),
        "best_test_model": str(best["model"]),
    }]).to_csv(output / "experiment_summary.csv", index=False)
