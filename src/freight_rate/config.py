"""Project paths and modelling settings: one place to change them."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# inputs (never modified)
DATA_RAW = ROOT / "data" / "raw"
TRAIN_TEST_CSV = DATA_RAW / "train_test.csv"
VALIDATION_CSV = DATA_RAW / "validation.csv"
TEMPLATE_CSV = DATA_RAW / "validation_predictions_template.csv"
DECEMBER_INPUTS_CSV = DATA_RAW / "december_chart_inputs.csv"

# outputs
SUBMISSION_DIR = ROOT / "submission"
PREDICTIONS_CSV = SUBMISSION_DIR / "validation_predictions.csv"
DECEMBER_PREDICTIONS_CSV = SUBMISSION_DIR / "december_chart_inputs.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "rate_model.pkl"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
REPORT_PDF = REPORTS_DIR / "Freight_Rate_Report.pdf"

# validation design
HOLDOUT_TRAIN_LAST_MONTH = 8          # train Jan-Aug, test Sep-Oct (2-month horizon like Nov-Dec)
ROLLING_TEST_MONTHS = range(6, 11)    # rolling-origin backtest: test Jun..Oct, each trained on prior months

# LightGBM stage-2 hyper-parameters
LGB_PARAMS = dict(
    objective="l1",  # robust to label noise; optimises absolute $ error per mile
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    cat_smooth=20,
    n_estimators=1500,
    verbose=-1,
    random_state=42,
)
