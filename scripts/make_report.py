"""Build reports/Freight_Rate_Report.pdf from the outputs of validate.py, train_predict.py and score.py."""
from __future__ import annotations

import json

import pandas as pd
from fpdf import FPDF

from freight_rate.config import FIGURES_DIR, REPORT_PDF, TABLES_DIR

TEAL = (6, 74, 86)


class Report(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120)
            self.cell(0, 6, "Freight Rate Prediction - Validation & Split Report", align="R")
            self.ln(8)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")

    def h1(self, text):
        self.ln(2)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*TEAL)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def para(self, text, size=10):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def bullets(self, items):
        self.set_font("Helvetica", "", 10)
        for item in items:
            self.set_x(self.l_margin + 3)
            self.multi_cell(0, 5, "- " + item, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def table(self, df: pd.DataFrame, widths, size=8.5, highlight_last=False):
        self.set_font("Helvetica", "B", size)
        self.set_fill_color(*TEAL)
        self.set_text_color(255)
        for col, w in zip(df.columns, widths, strict=True):
            self.cell(w, 6, str(col), border=0, fill=True, align="C")
        self.ln()
        self.set_text_color(0)
        for i, row in enumerate(df.itertuples(index=False)):
            bold = highlight_last and i == len(df) - 1
            self.set_font("Helvetica", "B" if bold else "", size)
            self.set_fill_color(240, 245, 246) if i % 2 else self.set_fill_color(255, 255, 255)
            for val, w in zip(row, widths, strict=True):
                txt = f"{val:,.2f}" if isinstance(val, float) else str(val)
                self.cell(w, 5.5, txt, fill=True, align="L" if not isinstance(val, float) else "R")
            self.ln()
        self.ln(2)


def main() -> None:
    holdout = pd.read_csv(TABLES_DIR / "holdout_sep_oct.csv")
    rolling = pd.read_csv(TABLES_DIR / "rolling_backtest.csv")
    summary = json.loads((TABLES_DIR / "validation_summary.json").read_text())
    final = json.loads((TABLES_DIR / "final_model.json").read_text())
    chosen = holdout.iloc[-1]
    clean = summary["holdout_clean_labels"]
    plausible_pct = 100 - summary["holdout_rows_implausible_labels"] / summary["holdout_rows"] * 100
    by_model = rolling.groupby("model")["MAPE_%"]
    roll_chosen = by_model.get_group(chosen["model"])
    roll_base = by_model.get_group(rolling["model"].iloc[0])
    cr = final["cleaning_report"]
    n_dropped = cr["rows_in"] - cr["rows_out"]

    pdf = Report(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*TEAL)
    pdf.cell(0, 12, "Freight Rate Prediction", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(90)
    pdf.cell(0, 6, "Machine Learning Engineer assessment - validation approach, data split and December chart",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(4)

    pdf.h1("1. Summary")
    pdf.bullets([
        "Task: predict posted_rate ($) for 12,000 loads dated Nov-Dec 2025, using 48,000 labelled loads from Jan-Oct 2025.",
        "Because the scoring loads are strictly in the future, every evaluation uses a time-based split. "
        "There is no random K-fold, because it would leak future market conditions into training.",
        "Final model: two stages. (1) A linear daily market level from market_index plus a time trend. "
        "(2) LightGBM (L1 loss) on rate-per-mile divided by that level, using lane geometry, equipment, weight, "
        "quote_signal and weekday.",
        f"Sep-Oct hold-out (trained on Jan-Aug): MAPE {chosen['MAPE_%']:.2f}%, MAE ${chosen['MAE']:.0f}, "
        f"median abs error ${chosen['MedAE']:.0f}. On the {plausible_pct:.1f}% "
        f"of hold-out loads with plausible labels: MAPE {clean['MAPE_%']:.2f}%, MAE ${clean['MAE']:.0f}.",
        f"Rolling monthly backtest (Jun-Oct): average MAPE {roll_chosen.mean():.1f}%, worst month {roll_chosen.max():.1f}%. "
        f"The simple baseline averages {roll_base.mean():.0f}%.",
    ])

    pdf.h1("2. Data quality issues and how they were handled")
    pdf.table(
        pd.DataFrame([
            ["Negative weight (292 rows)", "Magnitudes fit normal 5k-47.5k lb range", "Take absolute value"],
            ["Missing weight (300 + 165 scoring)", "Missing at random", "Equipment median + missing flag"],
            ["Missing market_index (374 + 249)", "A daily level (within-day sd 0.025)", "Fill with that day's mean"],
            [f"Corrupted rates ({n_dropped} rows, {n_dropped / cr['rows_in'] * 100:.1f}%)",
             "Rate is 0.2-0.5x or 2-5.5x its lane median", "Dropped from training only"],
            ["8 scoring cities unseen in training", "e.g. Chicago, Charlotte, San Diego", "No city IDs; lat/lon geometry"],
            ["Chart inputs lack lat/lon/market", "december_chart_inputs has 6 columns", "City lookup; daily market means"],
        ], columns=["Issue", "Evidence", "Treatment"]),
        widths=[60, 75, 45], size=8,
    )
    pdf.para("Labels are never removed from evaluation sets. Hold-out metrics are reported on all rows, and separately "
             "on the rows with plausible labels. About 1% of loads carry corrupted rates and account for most of the RMSE.")

    pdf.h1("3. How the development data was split and validated")
    pdf.para(
        "The scoring set (Nov-Dec) follows the labelled data (Jan-Oct) with no overlap, so validation copies that "
        "set-up: train on the past and test on later months. Two complementary schemes were used:"
    )
    pdf.bullets([
        "Primary hold-out: train Jan-Aug (38,477 loads), test Sep-Oct (9,523 loads). This 2-month-ahead horizon "
        "matches the Nov-Dec scoring horizon. It was used to compare model variants and feature sets.",
        "Rolling-origin backtest: for each month M from June to October, train on all months before M and test on M. "
        "This shows whether a choice holds up as market conditions change, rather than fitting one lucky split.",
        "No information from the test period's labels is used. The test period's own market_index values are "
        "used, because validation.csv provides them for Nov-Dec at prediction time.",
        "Label cleaning, medians and city coordinates are fitted inside each training window only.",
        "After the model was chosen, it was retrained on all of Jan-Oct before predicting Nov-Dec.",
    ])

    pdf.h1("4. Model comparison (Sep-Oct hold-out, all rows)")
    tbl = holdout[["model", "MAE", "MedAE", "MAPE_%", "Bias"]].rename(columns={"MAPE_%": "MAPE %", "MedAE": "Median AE"})
    pdf.table(tbl, widths=[100, 20, 22, 18, 20], highlight_last=True)
    mape = holdout.set_index("model")["MAPE_%"]
    raw_mape = mape[mape.index.str.startswith("LightGBM, all raw")].iloc[0]
    nolevel = "LightGBM, no market features, no level model"
    aug = rolling[rolling.test_month == "2025-08"].set_index("model")["MAPE_%"]
    pdf.para(
        f"Key finding: adding market_index directly to LightGBM makes it worse ({raw_mape:.1f}% vs "
        f"{chosen['MAPE_%']:.1f}%). market_index tracks the "
        "market level (daily corr. 0.7), but trees cannot extrapolate. Sep-Oct had January-like market_index values while "
        "rates had drifted higher, so the trees predicted January prices. The fix models the level linearly, "
        "normalising each load by its own lane's median so that lane mix cannot leak in. That level becomes an "
        "offset, and LightGBM learns only the lane, equipment and weight effects. "
        f"Fitted on Jan-Oct: level = {final['stage1_level']['log_market_index']:.3f} x log(market_index) "
        f"+ {final['stage1_level']['trend_per_year'] * 100:.1f}% per year."
    )
    pdf.para(
        f"The variant without a level model scores better on this one split ({mape[nolevel]:.1f}%), because the "
        "Jan-Aug average level happens to equal the Sep-Oct level. It fails when the market moves "
        f"(August below: {aug[nolevel]:.1f}% vs {aug[chosen['model']]:.1f}%). "
        "In a separate backtest of level forecasters 1-2 months ahead, market_index plus trend had a 1.6% average "
        "level error, against 2.8% for the historical average. The two-stage model was therefore chosen. "
        "Stage 2 averages three LightGBM seeds, which improved both the average and the worst backtest month. "
        "Tuning, lane price-history features and blending were also tested and rejected (docs/EXPERIMENTS.md)."
    )

    pdf.h1("5. Rolling-origin backtest")
    roll = rolling[["test_month", "train_months", "model", "MAE", "MAPE_%"]].rename(columns={"MAPE_%": "MAPE %"})
    roll["model"] = roll["model"].str.replace(" (equip x distance median, x market)", "", regex=False)
    pdf.table(roll, widths=[22, 24, 92, 20, 20], size=8)
    pdf.image(str(FIGURES_DIR / "rolling_backtest.png"), w=135)
    pdf.ln(2)
    pdf.image(str(FIGURES_DIR / "holdout_diagnostics.png"), w=180)
    pdf.para(
        "Left: predictions sit tightly on the diagonal. The scattered points are the corrupted labels described "
        "in section 2. Right: geometry (straight-line and road distance), equipment, quote_signal and weight drive "
        "rate-per-mile.", size=9)

    pdf.add_page()
    pdf.h1("6. Fixed December prediction chart (produced by score.py)")
    pdf.para(
        "Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. The chart inputs have no "
        "lat/lon, market_index or quote_signal. Coordinates come from the city lookup, and each day's market_index "
        "and quote_signal are that day's mean over the Nov-Dec scoring loads. "
        f"Predictions range from ${final['december_predictions']['min']:.0f} to ${final['december_predictions']['max']:.0f}, "
        "in line with this lane's history (Dry Van median $808 at lighter weights). The weekly wave follows December's "
        "daily market_index cycle, and the slight upward slope is the fitted trend."
    )
    pdf.image(str(FIGURES_DIR / "candidate_december.png"), w=180)

    pdf.h1("7. Limitations and next steps")
    pdf.bullets([
        "The time trend is estimated from 10 months and extrapolated 1-2 months; a longer history would let it be "
        "replaced with seasonality.",
        "Corrupted labels are identified by lane-relative rules. A dedicated anomaly model, or confirming with the "
        "data owner, would make that more principled.",
        "Prediction intervals (quantile LightGBM) would help pricing decisions on uncertain lanes.",
    ])

    pdf.output(str(REPORT_PDF))
    print(f"Wrote {REPORT_PDF}")


if __name__ == "__main__":
    main()
