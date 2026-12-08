# Loom talking points (2–3 min, camera on)

Speak in your own words; these are prompts, not a script to read.

**1. Intro (10 s)**
I built a model that predicts freight rates for 12,000 loads in Nov–Dec 2025, from 48,000 labelled loads covering Jan–Oct.

**2. Key findings from exploring the data (40 s)**
- Distance explains most of the rate (correlation 0.91), so I model **rate-per-mile**.
- Within a lane, rates are very consistent: 80% of loads are within ±5% of their lane's median.
- There's a market-wide price level that moves month to month. For long hauls it went from $1.84/mi in January to $2.04 in June, then back down.
- `market_index` tracks that level, but only weakly (elasticity ≈ 0.13), and there's also an upward drift of about 7% a year.
- `quote_signal` matters: removing it pushes MAPE from 4.1% to 4.5%.

**3. Data-quality issues (30 s)**
- 292 negative weights: a sign error, so I take the absolute value.
- Missing weight and market_index: filled with the equipment median and the day's mean market_index.
- About 1.3% of rates are 2–5× too high or too low compared with their lane. I drop them from training only; they're the scattered dots on the predicted-vs-actual plot.
- 8 cities in the scoring set never appear in training, so I use lat/lon instead of city names.
- The December chart file has no lat/lon or market data, so I look those up.

**4. Why this model (35 s)**
- My first try put market_index straight into LightGBM, and it got *worse* (5.5% MAPE). Trees can't extrapolate: Sep–Oct had January-like market_index values but higher prices.
- So I split the model in two:
  1. A small linear model for the daily market level (market_index + trend).
  2. LightGBM for the lane, equipment and weight effects.
- I used L1 loss because of the noisy labels.

**5. Training and validation, and the split (30 s)**
- The scoring months come after the training months, so I only used **time-based splits**. A random split would leak the future.
- Primary hold-out: train Jan–Aug, test Sep–Oct, the same 2-month horizon as Nov–Dec.
- Rolling backtest: train on all months before M, test on M, for June through October.
- The simpler model actually won the single Sep–Oct split, but only by luck: its average level happened to match. In August it fell to 8% MAPE, while the two-stage model held at 5.6%. That's why I chose the two-stage model.
- Results: MAPE 4.1% on all hold-out rows and 2.2% on clean labels, against 15–20% for the baseline.

**6. Code walkthrough (25 s)** — open these files on screen:
- `src/freight_rate/features.py`: `clean_labels` and the `Preprocessor`.
- `src/freight_rate/model.py`: `MarketLevel` (the lane-normalised daily level) and `RateModel` (the offset × LightGBM).
- `scripts/validate.py`: the hold-out and rolling backtest.
- `scripts/train_predict.py`: writes both prediction files, then `score.py` draws the December chart.
