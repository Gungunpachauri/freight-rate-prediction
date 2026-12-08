# Freight Rate Prediction

![CI](../../actions/workflows/ci.yml/badge.svg)

This project predicts the `posted_rate` ($) of 12,000 truck loads dated **Nov–Dec 2025**, learning from 48,000 labelled loads from **Jan–Oct 2025**.

| | Sep–Oct hold-out (trained Jan–Aug) | Rolling monthly backtest (Jun–Oct) |
|---|---|---|
| **MAPE** | **4.1%** (2.2% on plausible labels) | **4.3%** average · 5.6% worst month |
| **Median absolute error** | **$26** | |
| Baseline (equipment × distance median) | 19.7% | 15.1% |

Full write-up: [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf). Every experiment tried, including the rejected ones: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## The model

```
predicted_rate = distance × LightGBM_rpm(lane geometry, equipment, weight, quote_signal, weekday)
                          × exp( market_level(date) )

market_level(date) = 0.13 × log(market_index_day) + 6.7% × years      ← stage 1, linear
```

1. **Stage 1: market level (linear).** Each load's rate-per-mile is compared with the median of its own lane (pickup, delivery, equipment). Averaging that per day gives a market level that changes in lane mix can't distort. It is regressed on the daily `market_index` and a time trend. Trees can't extrapolate a trend, which is why this part is linear.
2. **Stage 2: LightGBM (L1 loss, 3-seed average).** It learns rate-per-mile divided by the market level, from:
   - straight-line distance, circuity and bearing
   - pickup and delivery lat/lon
   - equipment, weight, `quote_signal` and weekday

   City names are **not** features, because 8 scoring cities never appear in training.

### Why this design
- **Feeding `market_index` straight into LightGBM made it worse** (5.5% MAPE). Sep–Oct had January-like index values but higher prices, and the trees predicted January prices.
- **The model with no market level looked best on Sep–Oct (3.7%) by coincidence.** The Jan–Aug average level happened to match Sep–Oct. When the market moved in August, its error jumped to 8.1%, while the two-stage model's stayed at 5.6%.
- **`market_index` + trend is the best 1–2-month-ahead level forecaster:** 1.6% level error, against 2.8% for the historical average.

## Validation design
The scoring months come strictly **after** the labelled data, so every split is **time-based**. A random K-fold would leak future market conditions into training.

- **Primary hold-out:** train Jan–Aug and test Sep–Oct, the same 2-month horizon as Nov–Dec.
- **Rolling-origin backtest:** for each month M from June to October, train on all earlier months and test on M.
- Cleaning rules, medians and lookups are fitted inside each training window only. Test labels are never used.

## Data quality
| Issue | Treatment |
|---|---|
| 292 negative weights (magnitudes inside the normal 5k–47.5k lb range) | Take the absolute value (sign error) |
| Missing weight (300) / `market_index` (374) | Equipment median + missing flag / that day's mean `market_index` |
| ~1.3% corrupted rates: 0.2–0.5× or 2–5.5× their lane's median | Dropped from **training only**; evaluation keeps every row |
| 8 cities in the scoring set never appear in training | No city IDs; lat/lon geometry generalises |
| December chart inputs have no lat/lon / `market_index` / `quote_signal` | City-coordinate lookup; each day's mean market signals from the Nov–Dec loads |

## Project structure
```
├── data/raw/                    # provided inputs, never modified
├── src/freight_rate/            # installable package
│   ├── config.py                #   paths, validation design, hyper-parameters
│   ├── features.py              #   label cleaning, imputation, feature engineering
│   ├── model.py                 #   BaselineModel, MarketLevel (stage 1), RateModel (two-stage)
│   └── evaluation.py            #   metrics
├── scripts/
│   ├── run_pipeline.py          # one command: validate → train → score → report
│   ├── validate.py              # hold-out + rolling backtest of all model variants
│   ├── train_predict.py         # final fit on Jan–Oct, writes submission/
│   ├── make_report.py           # builds the PDF report
│   └── score.py                 # provided scorer (unmodified)
├── submission/                  # deliverables
│   ├── validation_predictions.csv     # load_id,predicted_rate (12,000 rows)
│   └── december_chart_inputs.csv      # December inputs with predicted_rate filled
├── reports/                     # Freight_Rate_Report.pdf, figures/, tables/
├── tests/                       # unit tests + checks on the deliverables
├── docs/                        # EXPERIMENTS.md: every experiment, incl. rejected ones
└── .github/workflows/ci.yml     # lint, tests and scorer run on every push
```

## Run it
Requires Python ≥ 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"

python scripts/run_pipeline.py         # everything, ~6 min
python scripts/run_pipeline.py --skip-validation   # retrain + predict + score + report only
pytest                                 # unit tests
```

Step by step:
```bash
python scripts/validate.py
python scripts/train_predict.py
python scripts/score.py --predictions submission/validation_predictions.csv \
    --december-predictions submission/december_chart_inputs.csv --output-dir reports/figures
python scripts/make_report.py
```

## December prediction chart
Fixed inputs: Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb. Only the date changes.

![December chart](reports/figures/candidate_december.png)
