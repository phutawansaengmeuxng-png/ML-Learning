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
    output = Path(__file__).resolve().parents[1] / "_result"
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
    joblib.dump({"model": tuned, "features": FEATURES, "params": params},
                output / "knn_model.joblib")
    (output / "best_parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return metrics
