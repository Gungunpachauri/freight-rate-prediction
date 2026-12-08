"""Run the whole pipeline end to end: validate -> train & predict -> score -> report.

    python scripts/run_pipeline.py              # everything (~4 min)
    python scripts/run_pipeline.py --skip-validation   # only retrain, predict, score, report
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from freight_rate.config import DECEMBER_PREDICTIONS_CSV, FIGURES_DIR, PREDICTIONS_CSV, ROOT


def run(*args: str) -> None:
    print(f"\n>>> {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-validation", action="store_true", help="skip the (slow) model comparison backtests")
    args = parser.parse_args()

    if not args.skip_validation:
        run("scripts/validate.py")
    run("scripts/train_predict.py")
    run("scripts/score.py", "--predictions", str(PREDICTIONS_CSV),
        "--december-predictions", str(DECEMBER_PREDICTIONS_CSV), "--output-dir", str(FIGURES_DIR))
    run("scripts/make_report.py")
    print("\nDone. Deliverables are in submission/ and reports/.")


if __name__ == "__main__":
    main()
