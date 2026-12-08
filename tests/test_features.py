import numpy as np
import pandas as pd
import pytest

from freight_rate.features import FEATURES, Preprocessor, clean_labels, haversine_miles


def make_loads(n_per_lane: int = 8) -> pd.DataFrame:
    lanes = [
        ("Lexington", 38.0, -84.5, "Fort Wayne", 41.1, -85.1, 360.0),
        ("Dallas", 32.8, -96.8, "Houston", 29.8, -95.4, 240.0),
    ]
    rows = []
    for i in range(n_per_lane):
        for pu, pla, plo, de, dla, dlo, dist in lanes:
            rows.append(dict(
                load_id=f"X-{len(rows)}", pickup=pu, delivery=de, pickup_lat=pla, pickup_lon=plo,
                delivery_lat=dla, delivery_lon=dlo, distance=dist, equipment="Dry Van",
                weight=30_000.0, date=f"2025-03-{i + 1:02d}", market_index=1.0, quote_signal=2.0,
                posted_rate=dist * 2.2,
            ))
    return pd.DataFrame(rows)


def test_haversine_known_distance():
    # New York -> Los Angeles is ~2,450 straight-line miles
    assert haversine_miles(40.71, -74.01, 34.05, -118.24) == pytest.approx(2445, rel=0.01)


def test_clean_labels_drops_corrupted_rates_only():
    df = make_loads()
    df.loc[0, "posted_rate"] *= 4       # mis-keyed: 4x its lane median
    df.loc[1, "posted_rate"] = 10.0     # absurdly low rate per mile
    cleaned, report = clean_labels(df)
    assert len(cleaned) == len(df) - 2
    assert report["rows_out"] == len(cleaned)
    assert {0, 1}.isdisjoint(cleaned.index)


def test_negative_weight_is_sign_corrected_and_missing_is_flagged():
    df = make_loads()
    df.loc[0, "weight"] = -25_000.0
    df.loc[1, "weight"] = np.nan
    pre = Preprocessor().fit(df)
    X = pre.transform(df)
    assert X.loc[0, "weight"] == 25_000.0
    assert X.loc[1, "weight_missing"] == 1 and X.loc[1, "weight"] > 0
    assert list(X.columns) == FEATURES


def test_transform_handles_december_style_rows_without_coordinates_or_market():
    df = make_loads()
    pre = Preprocessor().fit(df)
    chart = pd.DataFrame({"pickup": ["Lexington"], "delivery": ["Fort Wayne"], "distance": [360.0],
                          "equipment": ["Dry Van"], "weight": [32_000.0], "date": ["2025-12-01"]})
    X = pre.transform(chart)
    assert X.loc[0, "pickup_lat"] == pytest.approx(38.0)
    assert np.isfinite(X[["market_index", "market_index_day", "quote_signal"]].to_numpy(float)).all()


def test_unseen_city_becomes_missing_category_but_keeps_coordinates():
    df = make_loads()
    pre = Preprocessor().fit(df)
    new = df.head(1).assign(pickup="Chicago", pickup_lat=41.9, pickup_lon=-87.6)
    X = pre.transform(new)
    assert pd.isna(X.loc[new.index[0], "pickup"])
    assert X.loc[new.index[0], "pickup_lat"] == pytest.approx(41.9)
