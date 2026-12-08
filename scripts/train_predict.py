"""Train the final model on all of Jan-Oct 2025 and write both deliverable files.

Outputs
- submission/validation_predictions.csv     load_id,predicted_rate for the 12,000 Nov-Dec loads
- submission/december_chart_inputs.csv     the given 31 rows with predicted_rate filled in
- models/rate_model.pkl                    the fitted model
- reports/tables/final_model.json          stage-1 coefficients and the training summary
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from freight_rate.config import (
    DECEMBER_INPUTS_CSV,
    DECEMBER_PREDICTIONS_CSV,
    MODEL_PATH,
    PREDICTIONS_CSV,
    SUBMISSION_DIR,
    TABLES_DIR,
    TEMPLATE_CSV,
    TRAIN_TEST_CSV,
    VALIDATION_CSV,
)
from freight_rate.model import CHOSEN_FEATURES, chosen_model


def main() -> None:
    dev = pd.read_csv(TRAIN_TEST_CSV, parse_dates=["date"])
    scoring = pd.read_csv(VALIDATION_CSV, parse_dates=["date"])
    template = pd.read_csv(TEMPLATE_CSV)
    december = pd.read_csv(DECEMBER_INPUTS_CSV)

    # The Nov-Dec feature file (no labels) supplies the daily market_index for those days
    model = chosen_model().fit(dev, market_reference=scoring)

    # 1) 12,000 scoring loads, written in the template's order
    scoring["predicted_rate"] = model.predict(scoring)
    out = template[["load_id"]].merge(scoring[["load_id", "predicted_rate"]], on="load_id", how="left", validate="1:1")
    assert out["predicted_rate"].notna().all() and len(out) == 12_000
    out["predicted_rate"] = out["predicted_rate"].round(2)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PREDICTIONS_CSV, index=False)

    # 2) December chart: fixed lane, only the date changes. This file has no lat/lon,
    #    market_index or quote_signal. Coordinates come from the city lookup; the
    #    market level and quote signal use each day's mean across the Nov-Dec scoring loads.
    december["predicted_rate"] = np.round(model.predict(december.drop(columns=["predicted_rate"])), 2)
    december.to_csv(DECEMBER_PREDICTIONS_CSV, index=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)

    a, b, c = model.level.coef
    summary = {
        "train_rows_after_cleaning": model.cleaning_report["rows_out"],
        "cleaning_report": model.cleaning_report,
        "stage1_level": {"intercept": round(a, 5), "log_market_index": round(b, 5), "trend_per_year": round(c, 5)},
        "features_stage2": CHOSEN_FEATURES,
        "validation_predictions": out["predicted_rate"].describe().round(2).to_dict(),
        "december_predictions": december["predicted_rate"].describe().round(2).to_dict(),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "final_model.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(december[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
