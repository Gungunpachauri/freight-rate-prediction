"""Time-based validation of the development data (data/raw/train_test.csv).

The 12k scoring loads are Nov-Dec 2025, i.e. strictly after the Jan-Oct labelled
data, so a random split would leak future market conditions into training.
We therefore validate the way the model will be used:

1. Primary hold-out: train Jan-Aug, test Sep-Oct (a 2-month-ahead horizon, like Nov-Dec).
2. Rolling-origin backtest: for each month M in Jun..Oct, train on all months < M, test on M.

Outputs go to reports/tables and reports/figures and are used in the PDF report.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.config import FIGURES_DIR, HOLDOUT_TRAIN_LAST_MONTH, ROLLING_TEST_MONTHS, TABLES_DIR, TRAIN_TEST_CSV
from freight_rate.evaluation import metrics
from freight_rate.features import FEATURES
from freight_rate.model import BaselineModel, RateModel, chosen_model

CHOSEN = "Two-stage: market level + LightGBM (chosen)"


def load_dev() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_TEST_CSV, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    return df


def evaluate(train, test, model_factory):
    # market_index of the test period is known at prediction time (it is a feature
    # in validation.csv), so the test features (never labels) may serve as market reference.
    m = model_factory()
    if isinstance(m, RateModel):
        m.fit(train, market_reference=test.drop(columns=["posted_rate"]))
    else:
        m.fit(train)
    return m, m.predict(test)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dev = load_dev()

    no_market = [f for f in FEATURES if f not in ("market_index", "market_index_day")]
    lane_geo = [f for f in no_market if f not in ("pickup", "delivery")]
    candidates = {
        "Baseline (equip x distance median, x market)": BaselineModel,
        "LightGBM, all raw features (incl. market_index, city IDs)": lambda: RateModel(use_level=False),
        "LightGBM, no market features, no level model": lambda: RateModel(features=lane_geo, use_level=False),
        "Two-stage, stage 2 without quote_signal": lambda: RateModel(features=[f for f in lane_geo if f != "quote_signal"]),
        "Two-stage, stage 2 with city IDs": lambda: RateModel(features=no_market),
        CHOSEN: chosen_model,
    }

    # 1) primary 2-month-ahead hold-out
    train, test = dev[dev.month <= HOLDOUT_TRAIN_LAST_MONTH], dev[dev.month > HOLDOUT_TRAIN_LAST_MONTH]
    rows, best_pred, best_model = [], None, None
    for name, factory in candidates.items():
        model, pred = evaluate(train, test, factory)
        rows.append({"model": name, **metrics(test.posted_rate, pred)})
        if name == CHOSEN:
            best_pred, best_model = pred, model
        print(f"{name:48s} {rows[-1]}")
    holdout = pd.DataFrame(rows).round(3)
    holdout.to_csv(TABLES_DIR / "holdout_sep_oct.csv", index=False)

    # same hold-out, excluding the ~0.3% implausible labels (shows what drives RMSE)
    rpm = test.posted_rate / test.distance
    clean_mask = rpm.between(0.75, 6.0)
    clean_metrics = metrics(test.posted_rate[clean_mask], best_pred[clean_mask.to_numpy()])

    # 2) rolling-origin monthly backtest for the chosen model and baseline
    roll = []
    for month in ROLLING_TEST_MONTHS:
        tr, te = dev[dev.month < month], dev[dev.month == month]
        for name in ("Baseline (equip x distance median, x market)", "LightGBM, no market features, no level model", CHOSEN):
            _, pred = evaluate(tr, te, candidates[name])
            roll.append({"test_month": f"2025-{month:02d}", "train_months": f"Jan-{pd.Timestamp(2025, month - 1, 1):%b}",
                         "model": name, "n_test": len(te), **metrics(te.posted_rate, pred)})
    rolling = pd.DataFrame(roll).round(3)
    rolling.to_csv(TABLES_DIR / "rolling_backtest.csv", index=False)
    print(rolling.to_string())

    importance = best_model.feature_importance()
    importance.round(4).to_csv(TABLES_DIR / "feature_importance.csv", header=["gain_share"])

    # error by equipment on the hold-out
    by_equipment = (
        pd.DataFrame({"equipment": test.equipment.values, "y": test.posted_rate.values, "p": best_pred})
        .groupby("equipment")
        .apply(lambda g: pd.Series(metrics(g.y, g.p)), include_groups=False)
        .round(2)
    )
    by_equipment.to_csv(TABLES_DIR / "holdout_by_equipment.csv")

    summary = {
        "holdout_clean_labels": {k: round(v, 3) for k, v in clean_metrics.items()},
        "holdout_rows": int(len(test)),
        "holdout_rows_implausible_labels": int((~clean_mask).sum()),
        "cleaning_report_train": best_model.cleaning_report,
    }
    (TABLES_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ax[0].scatter(test.posted_rate, best_pred, s=3, alpha=0.25, color="#064A56")
    lim = [0, np.percentile(test.posted_rate, 99.5)]
    ax[0].plot(lim, lim, color="#C0392B", lw=1)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Actual posted_rate ($)", ylabel="Predicted ($)",
              title="Hold-out Sep-Oct: predicted vs actual")
    importance.head(12)[::-1].plot.barh(ax=ax[1], color="#064A56")
    ax[1].set(title="Feature importance (gain share)", xlabel="")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "holdout_diagnostics.png")
    plt.close(fig)

    piv = rolling.pivot(index="test_month", columns="model", values="MAPE_%")
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    palette = {"Baseline (equip x distance median, x market)": "#B8C4C7",
               "LightGBM, no market features, no level model": "#E08E45", CHOSEN: "#064A56"}
    for col in piv.columns:
        ax.plot(piv.index, piv[col], marker="o", lw=2.2 if col == CHOSEN else 1.5, color=palette.get(col, "grey"),
                label=col.replace(" (equip x distance median, x market)", ""))
    ax.legend(fontsize=7, frameon=False)
    ax.set(title="Rolling-origin backtest: MAPE by test month", ylabel="MAPE (%)", xlabel="")
    ax.grid(axis="y", color="#D9E2E4")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rolling_backtest.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
