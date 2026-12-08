"""Checks on the committed deliverables (skipped until train_predict.py has produced them)."""
import pandas as pd
import pytest

from freight_rate.config import DECEMBER_PREDICTIONS_CSV, PREDICTIONS_CSV, TEMPLATE_CSV


@pytest.mark.skipif(not PREDICTIONS_CSV.exists(), reason="run scripts/train_predict.py first")
def test_predictions_match_template_exactly():
    pred = pd.read_csv(PREDICTIONS_CSV)
    template = pd.read_csv(TEMPLATE_CSV)
    assert list(pred.columns) == ["load_id", "predicted_rate"]
    assert pred["load_id"].tolist() == template["load_id"].tolist()
    assert pred["predicted_rate"].notna().all() and (pred["predicted_rate"] > 0).all()


@pytest.mark.skipif(not DECEMBER_PREDICTIONS_CSV.exists(), reason="run scripts/train_predict.py first")
def test_december_predictions_cover_every_day():
    dec = pd.read_csv(DECEMBER_PREDICTIONS_CSV, parse_dates=["date"])
    assert len(dec) == 31 and dec["date"].is_unique
    assert dec["predicted_rate"].between(300, 3000).all()
