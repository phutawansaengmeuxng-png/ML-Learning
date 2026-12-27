"""Fit a scaled KNN classifier and tune k on a chronological validation period."""
from itertools import product

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _code.preprocess import FEATURES


def make_model(k=5, weights="uniform"):
    return Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric="minkowski", p=2)),
    ])


def tune_model(splits):
    train, validation = splits["train"], splits["validation"]
    records = []
    for k, weights in product([3, 5, 7, 11, 15, 21], ["uniform", "distance"]):
        model = make_model(k, weights)
        model.fit(train[FEATURES], train["label"])
        score = f1_score(
            validation["label"], model.predict(validation[FEATURES]),
            labels=[0, 1, 2], average="macro", zero_division=0,
        )
        records.append({"k": k, "weights": weights, "validation_macro_f1": score})
    results = pd.DataFrame(records).sort_values(
        ["validation_macro_f1", "k", "weights"], ascending=[False, True, True]
    ).reset_index(drop=True)
    best = results.iloc[0]
    params = {"k": int(best["k"]), "weights": str(best["weights"])}
    training = pd.concat([train, validation])
    baseline = make_model(5, "uniform").fit(training[FEATURES], training["label"])
    tuned = make_model(**params).fit(training[FEATURES], training["label"])
    return baseline, tuned, params, results
