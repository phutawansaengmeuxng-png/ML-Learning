# ML-03-Classification
"""Run all six stages of the household electricity classification project."""
import time

import load_data
import plot_data
import preprocess
import decision_tree
import fine_tune
import dt_test


def main():
    start = time.time()
    steps = [
        ("1. Load and summarize", load_data.main),
        ("2. Explore data", plot_data.main),
        ("3. Prepare time features and labels", preprocess.main),
        ("4. Train baseline tree", decision_tree.main),
        ("5. Tune tree", fine_tune.main),
        ("6. Evaluate on held-out data", dt_test.main),
    ]
    for name, step in steps:
        print("\n==========", name, "==========")
        step()
    print("Finished in %.1f seconds" % (time.time() - start))
    print("See result_csv/, result_plot/ and model/.")


if __name__ == "__main__":
    main()
