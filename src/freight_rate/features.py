"""Data cleaning and feature engineering for freight rate prediction.

All "fitted" values (medians, city coordinates, daily market levels) are learned
from the data passed to `Preprocessor.fit` so the same transform can be applied
to the hold-out months, the 12k validation loads and the December chart inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MILES = 3958.8

# Rate-per-mile bounds used to drop implausible labels from TRAINING only.
# The 0.1% / 99.9% quantiles of rate-per-mile are ~0.44 and ~10; the bulk of
# the market sits between $1.6 and $3.2 per mile.
RPM_MIN, RPM_MAX = 0.75, 6.0

WEIGHT_MIN, WEIGHT_MAX = 5_000.0, 47_500.0

NUMERIC_FEATURES = [
    "distance",
    "log_distance",
    "haversine",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "d_lat",
    "d_lon",
    "bearing",
    "weight",
    "weight_missing",
    "market_index",
    "market_index_day",
    "quote_signal",
    "day_of_week",
]
CATEGORICAL_FEATURES = ["equipment", "pickup", "delivery"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


# A load whose rate-per-mile is below 0.6x or above 1.6x the median of its own
# lane (pickup, delivery, equipment) is treated as a corrupted label. About 80% of
# loads sit within +/-5% of their lane median; the ~1.4% outliers sit at 0.2-0.5x
# or 2-5.5x, which looks like mis-keyed rates rather than genuine market moves.
LANE_RATIO_MIN, LANE_RATIO_MAX = 0.6, 1.6
MIN_LANE_LOADS = 5


def clean_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows whose posted_rate is implausible (training only, never applied to scoring rows)."""
    rpm = df["posted_rate"] / df["distance"]
    abs_bad = (rpm < RPM_MIN) | (rpm > RPM_MAX) | df["posted_rate"].le(0)
    lane = rpm.groupby([df["pickup"], df["delivery"], df["equipment"]])
    ratio = rpm / lane.transform("median")
    lane_bad = (lane.transform("size") >= MIN_LANE_LOADS) & ~ratio.between(LANE_RATIO_MIN, LANE_RATIO_MAX)
    bad = abs_bad | lane_bad
    report = {
        "rows_in": len(df),
        "rpm_too_low": int((rpm < RPM_MIN).sum()),
        "rpm_too_high": int((rpm > RPM_MAX).sum()),
        "off_lane_median": int((lane_bad & ~abs_bad).sum()),
        "rows_out": int((~bad).sum()),
    }
    return df.loc[~bad].copy(), report


class Preprocessor:
    """Learns lookups from labelled data, then builds the model matrix for any frame."""

    def fit(self, df: pd.DataFrame, market_reference: pd.DataFrame | None = None) -> Preprocessor:
        w = self._fix_weight_sign(df["weight"])
        self.weight_median_by_equipment = w.groupby(df["equipment"]).median().to_dict()
        self.weight_median = float(w.median())
        self.quote_signal_median = float(df["quote_signal"].median())

        coords = pd.concat(
            [
                df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
                df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            ]
        )
        self.city_coords = coords.groupby("city")[["lat", "lon"]].median()
        self.known_cities = sorted(self.city_coords.index)
        self.equipment_levels = sorted(df["equipment"].dropna().unique())

        # market_index is essentially a daily market level (within-day std ~0.025 vs
        # across-day std ~0.17). Daily means are a robust de-noised version of it
        # and let us fill gaps. Feature-only data (no labels) may be added as a reference.
        ref = df if market_reference is None else pd.concat([df, market_reference])
        self.daily_market = self._daily_market(ref)
        self.daily_quote = ref.groupby(pd.to_datetime(ref["date"]).dt.normalize())["quote_signal"].mean()
        return self

    @staticmethod
    def _fix_weight_sign(weight: pd.Series) -> pd.Series:
        # 292 loads have negative weights whose magnitudes sit inside the normal
        # 5k-47.5k lb range: treat as a sign-entry error.
        w = weight.copy()
        neg = w < 0
        w[neg] = -w[neg]
        w[(w < WEIGHT_MIN) | (w > WEIGHT_MAX)] = np.nan
        return w

    @staticmethod
    def _daily_market(df: pd.DataFrame) -> pd.Series:
        return df.groupby(pd.to_datetime(df["date"]).dt.normalize())["market_index"].mean().dropna()

    def add_market_reference(self, df: pd.DataFrame) -> None:
        """Add daily market levels from unlabelled loads (e.g. Nov-Dec validation features)."""
        extra = self._daily_market(df)
        self.daily_market = extra.combine_first(self.daily_market).sort_index()
        extra_q = df.groupby(pd.to_datetime(df["date"]).dt.normalize())["quote_signal"].mean()
        self.daily_quote = extra_q.combine_first(self.daily_quote).sort_index()

    def _lookup_daily(self, series: pd.Series, dates: pd.Series) -> pd.Series:
        # exact day if known, otherwise carry the most recent known day forward
        idx = series.index
        pos = idx.searchsorted(dates.values, side="right") - 1
        pos = np.clip(pos, 0, len(idx) - 1)
        return pd.Series(series.values[pos], index=dates.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        dates = pd.to_datetime(df["date"]).dt.normalize()

        for side in ("pickup", "delivery"):
            for c in ("lat", "lon"):
                col = f"{side}_{c}"
                looked_up = df[side].map(self.city_coords[c])
                out[col] = df[col].astype(float) if col in df else looked_up
                out[col] = out[col].fillna(looked_up)

        out["distance"] = df["distance"].astype(float)
        out["log_distance"] = np.log1p(out["distance"])
        out["haversine"] = haversine_miles(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
        out["circuity"] = out["distance"] / out["haversine"].clip(lower=1)
        out["d_lat"] = out["delivery_lat"] - out["pickup_lat"]
        out["d_lon"] = out["delivery_lon"] - out["pickup_lon"]
        out["bearing"] = bearing_deg(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)

        w = self._fix_weight_sign(df["weight"].astype(float))
        out["weight_missing"] = w.isna().astype(int)
        fill = df["equipment"].map(self.weight_median_by_equipment).fillna(self.weight_median)
        out["weight"] = w.fillna(fill)

        day_market = self._lookup_daily(self.daily_market, dates)
        mi = df["market_index"].astype(float) if "market_index" in df else pd.Series(np.nan, index=df.index)
        out["market_index"] = mi.fillna(day_market)
        out["market_index_day"] = day_market

        if "quote_signal" in df:
            out["quote_signal"] = df["quote_signal"].astype(float).fillna(self.quote_signal_median)
        else:
            out["quote_signal"] = self._lookup_daily(self.daily_quote, dates)

        out["day_of_week"] = dates.dt.dayofweek

        out["equipment"] = pd.Categorical(df["equipment"], categories=self.equipment_levels)
        # unseen cities become NaN categories; the model then relies on lat/lon
        out["pickup"] = pd.Categorical(df["pickup"], categories=self.known_cities)
        out["delivery"] = pd.Categorical(df["delivery"], categories=self.known_cities)
        return out[FEATURES]
