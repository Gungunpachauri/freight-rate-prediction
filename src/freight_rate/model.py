"""Models: a simple baseline and the two-stage market-level + LightGBM rate model."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import LGB_PARAMS
from .features import FEATURES, Preprocessor, clean_labels

# Stage-2 features of the chosen model: lane geometry, equipment, weight, quote_signal, weekday.
# market_index is handled by MarketLevel (stage 1); city IDs are dropped because 8 scoring
# cities never appear in training.
CHOSEN_FEATURES = [f for f in FEATURES if f not in ("market_index", "market_index_day", "pickup", "delivery")]
CHOSEN_SEEDS = (1, 2, 3)


def chosen_model() -> RateModel:
    """The final model configuration, shared by validation and final training."""
    return RateModel(features=CHOSEN_FEATURES, seeds=CHOSEN_SEEDS)


class BaselineModel:
    """Median rate-per-mile by equipment x distance band, scaled by the daily market index."""

    BANDS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 10_000]

    def fit(self, train: pd.DataFrame) -> BaselineModel:
        train, _ = clean_labels(train)
        mi = train["market_index"].fillna(train["market_index"].median())
        rpm_adj = train["posted_rate"] / train["distance"] / mi
        band = pd.cut(train["distance"], self.BANDS)
        self.table = rpm_adj.groupby([train["equipment"], band], observed=True).median()
        self.mi_median = float(mi.median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        band = pd.cut(df["distance"], self.BANDS)
        keys = list(zip(df["equipment"], band, strict=True))
        rpm = np.array([self.table.get(k, self.table.median()) for k in keys])
        mi = df["market_index"].fillna(self.mi_median).to_numpy()
        return rpm * mi * df["distance"].to_numpy()



EPOCH = pd.Timestamp("2025-01-01")
MIN_LOADS_PER_LANE = 5


class MarketLevel:
    """Stage 1: the market-wide price level for a day.

    For each load, take log(rate-per-mile) relative to the median of its own lane
    (pickup, delivery, equipment). Averaging that per day gives a level that lane
    mix cannot contaminate. We then fit

        level_d = a + b * log(market_index_d) + c * years_since_2025-01-01

    Rolling backtests (train on months < M, forecast M and M+1) put this at an
    average 1.6% level error. Using the historical average gives 2.8%, and
    market_index alone gives 2.2%. Trees cannot extrapolate a trend, so this
    linear part sits outside LightGBM.
    """

    def fit(self, train: pd.DataFrame, market_index_day: pd.Series) -> MarketLevel:
        log_rpm = np.log(train["posted_rate"] / train["distance"])
        lane = [train["pickup"], train["delivery"], train["equipment"]]
        grp = log_rpm.groupby(lane)
        keep = grp.transform("size") >= MIN_LOADS_PER_LANE
        rel = (log_rpm - grp.transform("median"))[keep]
        daily = (
            pd.DataFrame({"rel": rel, "mi": market_index_day[keep], "d": pd.to_datetime(train["date"][keep]).dt.normalize()})
            .groupby("d")
            .mean()
        )
        self.coef, *_ = np.linalg.lstsq(self._design(daily.index, daily["mi"]), daily["rel"].to_numpy(), rcond=None)
        self.daily_level = daily["rel"]
        return self

    @staticmethod
    def _design(dates, mi) -> np.ndarray:
        years = (pd.DatetimeIndex(dates) - EPOCH).days.to_numpy() / 365.25
        return np.c_[np.ones(len(years)), np.log(np.asarray(mi, float)), years]

    def log_offset(self, dates: pd.Series, market_index_day: pd.Series) -> np.ndarray:
        return self._design(pd.to_datetime(dates).dt.normalize(), market_index_day) @ self.coef


class RateModel:
    """Two-stage freight rate model.

    Stage 1 (MarketLevel): the daily market level from market_index plus a linear time trend.
    Stage 2 (LightGBM, L1 loss): rate-per-mile divided by that level, from lane geometry
    (lat/lon, distance, circuity, bearing), equipment, weight, quote_signal and weekday.

        predicted_rate = distance * stage2_rpm * exp(stage1_level)

    `seeds`: stage 2 is averaged over one LightGBM per seed (bagging variance reduction).
    """

    def __init__(
        self,
        params: dict | None = None,
        features: list[str] | None = None,
        use_level: bool = True,
        seeds: tuple[int, ...] = (42,),
    ):
        self.params = {**LGB_PARAMS, **(params or {})}
        self.features = features or FEATURES
        self.use_level = use_level
        self.seeds = seeds

    def _offset(self, df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
        if not self.use_level:
            return np.zeros(len(df))
        return self.level.log_offset(df["date"], X["market_index_day"])

    def fit(self, train: pd.DataFrame, market_reference: pd.DataFrame | None = None) -> RateModel:
        train, self.cleaning_report = clean_labels(train)
        self.pre = Preprocessor().fit(train)
        if market_reference is not None:
            self.pre.add_market_reference(market_reference)
        X = self.pre.transform(train)
        if self.use_level:
            self.level = MarketLevel().fit(train, X["market_index_day"])
        y = train["posted_rate"] / train["distance"] / np.exp(self._offset(train, X))
        self.models = [
            lgb.LGBMRegressor(**{**self.params, "random_state": seed}).fit(X[self.features], y) for seed in self.seeds
        ]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.pre.transform(df)
        stage2 = np.mean([m.predict(X[self.features]) for m in self.models], axis=0)
        rpm = stage2 * np.exp(self._offset(df, X))
        return np.clip(rpm, 0.5, None) * df["distance"].to_numpy(dtype=float)

    def feature_importance(self) -> pd.Series:
        gain = np.sum([m.booster_.feature_importance(importance_type="gain") for m in self.models], axis=0)
        return pd.Series(gain, index=self.features).sort_values(ascending=False) / gain.sum()

