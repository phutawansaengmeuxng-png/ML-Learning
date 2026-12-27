"""Run preprocessing, KNN tuning, evaluation, and code-generated plots."""
import argparse

import pandas as pd

from _code.knn_model import tune_model
from _code.load_data import DEFAULT_FILE, load_data
from _code.preprocess import prepare_data, write_summary
from _evaluation.evaluate import evaluate_models
from _plot_result.plot_result import create_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_FILE), help="Path to household_power_consumption.txt")
    parser.add_argument("--download", action="store_true", help="Download the Kaggle data if missing")
    args = parser.parse_args()
    minutes = load_data(args.data, download=args.download)
    splits, summary, daily_kwh = prepare_data(minutes)
    write_summary(summary)
    baseline, tuned, params, tuning = tune_model(splits)
    scores = evaluate_models(splits, baseline, tuned, params, tuning)
    all_examples = pd.concat(splits.values()).sort_index()
    all_examples[["daily_kwh", "label"]].to_csv("_result/daily_classification.csv", index_label="date")
    create_plots(daily_kwh, splits)
    print("Selected parameters:", params)
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("Saved CSV results in _result/ and figures in _plot_result/.")


if __name__ == "__main__":
    main()
