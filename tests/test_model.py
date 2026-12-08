import numpy as np
import pandas as pd
import pytest

from freight_rate.evaluation import metrics
from freight_rate.model import CHOSEN_FEATURES, RateModel


def synthetic_market(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Loads whose price = distance x lane rate x equipment premium x market level."""
    rng = np.random.default_rng(seed)
    cities = {f"C{i}": (rng.uniform(29, 44), rng.uniform(-120, -72)) for i in range(12)}
    names = list(cities)
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    mi_by_day = pd.Series(1 + 0.2 * np.sin(np.arange(len(dates)) / 20), index=dates)
    rows = []
    for _ in range(n):
        pu, de = rng.choice(names, 2, replace=False)
        d = dates[rng.integers(len(dates))]
        dist = float(rng.uniform(100, 2500))
        equip = rng.choice(["Dry Van", "Reefer", "Flatbed"])
        level = mi_by_day[d] ** 0.15
        rpm = (2.0 + 300 / dist) * {"Dry Van": 1.0, "Reefer": 1.12, "Flatbed": 1.08}[equip] * level
        rows.append(dict(pickup=pu, delivery=de, pickup_lat=cities[pu][0], pickup_lon=cities[pu][1],
                         delivery_lat=cities[de][0], delivery_lon=cities[de][1], distance=dist,
                         equipment=equip, weight=float(rng.uniform(10_000, 45_000)), date=d,
                         market_index=mi_by_day[d], quote_signal=float(rng.normal(2, 0.2)),
                         posted_rate=dist * rpm * rng.normal(1, 0.01)))
    return pd.DataFrame(rows)


def test_two_stage_model_learns_and_predicts_positive_rates():
    df = synthetic_market()
    train, test = df[df.date < "2025-09-01"], df[df.date >= "2025-09-01"]
    model = RateModel(features=CHOSEN_FEATURES, params={"n_estimators": 300}).fit(train)
    pred = model.predict(test)
    assert (pred > 0).all() and len(pred) == len(test)
    assert metrics(test.posted_rate, pred)["MAPE_%"] < 5


def test_metrics_values():
    m = metrics([100, 200], [110, 190])
    assert m["MAE"] == 10 and m["Bias"] == 0 and m["MAPE_%"] == pytest.approx(7.5)
