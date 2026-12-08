# Experiment log

Every candidate is scored with the same protocol:
- **Rolling-origin backtest:** for each test month M from June to October, train on all months before M and test on M.
- **Primary hold-out:** train Jan–Aug, test Sep–Oct.

MAPE is on all rows. "Clean" excludes the ~1% of loads with corrupted labels; those loads are still never removed from evaluation.

## 1. Feature set and model structure (decided)

| Variant | Sep–Oct MAPE | Rolling avg MAPE | Worst month |
|---|---|---|---|
| Baseline: equipment × distance-band median × market_index | 19.7% | 15.1% | 22.0% |
| LightGBM, all raw features (market_index, city IDs) | 5.5% | – | – |
| LightGBM, no market features, no level model | **3.7%** | 4.8% | 8.1% (Aug) |
| Two-stage with an equipment × band-normalised level | 4.3% | – | – |
| **Two-stage with a lane-normalised level (chosen)** | 4.1% | **4.4%** | **5.6%** |

**Why market_index can't go straight into the trees:** Sep–Oct had January-like index values but higher rates, and trees can't extrapolate. The variant with no level model wins the single Sep–Oct split only because the Jan–Aug average level happens to match Sep–Oct. In August, when the market moved, its error jumped to 8.1%.

## 2. Forecasting the market level 1–2 months ahead

Each method is backtested on the daily lane-normalised level series. Errors are mean absolute level error, averaged over the six forecast windows, then the worst window.

| Method | Average | Worst |
|---|---|---|
| Historical average | 2.84% | 5.1% |
| Last 30 days | 2.31% | 3.7% |
| Linear time trend | 3.30% | 6.2% |
| log(market_index) | 2.18% | 4.0% |
| **log(market_index) + trend (chosen)** | **1.64%** | **3.6%** |
| log(market_index) lagged 7 days + trend | 1.68% | 3.6% |
| 7-day rolling market_index + trend | 2.40% | 6.3% |

The market level moves the same way for Dry Van, Reefer and Flatbed, and for short, medium and long hauls (all about −4.5% in January and +3.5 to +4.8% in June). So one shared level is enough; per-equipment levels add nothing.

## 3. Stage-2 upgrades (rolling backtest, Jun–Oct)

| Variant | Avg MAPE | Clean MAPE | Worst month | Sep–Oct MAPE | Kept? |
|---|---|---|---|---|---|
| Single LightGBM (seed 42) | 4.362% | 2.506% | 5.65% | 4.117% | – |
| + out-of-fold lane / city-pair price history | 4.405% | 2.551% | 5.74% | 4.134% | No: geometry already captures the lane |
| num_leaves 127, min_child_samples 20 | 4.371% | 2.515% | 5.70% | 4.115% | No |
| learning rate 0.05, 3,000 trees | 4.350% | 2.496% | 5.61% | 4.117% | No: within noise |
| 50/50 blend with the no-level model | 4.305% | 2.458% | **6.77%** | 3.754% | No: worse worst month (August) |
| **Average of 3 seeds** | **4.345%** | **2.489%** | **5.58%** | 4.124% | **Yes:** better average and worst month |

## 4. Data cleaning

| Variant | Sep–Oct MAPE |
|---|---|
| Absolute $/mile bounds only (0.75–6.0) | 4.18% |
| **+ lane-relative filter: drop rates outside 0.6–1.6× their lane median (training only)** | **4.12%** |
