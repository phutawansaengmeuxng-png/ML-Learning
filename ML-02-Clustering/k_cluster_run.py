"""Run EEG clustering and generate figures from the Kaggle dataset."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ("src/eeg_clustering.py", "src/plot_results.py")


def main() -> None:
    for step in STEPS:
        print(f"\n========== {step} ==========")
        subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, check=True)
    print("\nDone. See outputs/ for CSV/JSON results and figures/ for PNG plots.")


if __name__ == "__main__":
    main()

