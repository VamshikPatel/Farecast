"""Central configuration: paths, dataset, features and monitoring thresholds."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
LOG_DIR = Path("/tmp/farecast/logs") if IS_VERCEL else ROOT / "logs"

for d in (DATA_DIR, RAW_DIR, MODEL_DIR, REPORT_DIR, LOG_DIR):
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

MODEL_PATH = MODEL_DIR / "model.joblib"          # current production model
PREDICTION_LOG = LOG_DIR / "predictions.csv"      # every API prediction is appended here
MONITOR_REPORT = REPORT_DIR / "monitoring_report.json"
RETRAIN_REPORT = REPORT_DIR / "retraining_report.json"
RECENT_DATA_WEIGHT = 3.0      # on retraining, new data counts 3x as much as all old data combined

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Dataset: "Flight Price Prediction" (Kaggle, Shubham Bathwal, 2022)
# 300,153 real one-way fares scraped from EaseMyTrip for flights between India's
# six metro cities (Feb–Mar 2022). Download Clean_Dataset.csv from
#   https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction
# and place it at data/raw/Clean_Dataset.csv  (or run: python run_pipeline.py --download
# if you have the Kaggle CLI configured).
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "shubhambathwal/flight-price-prediction"
RAW_CSV = RAW_DIR / "Clean_Dataset.csv"

CATEGORICAL = ["airline", "source_city", "destination_city", "departure_time",
               "arrival_time", "stops", "class"]
NUMERIC = ["duration", "days_left"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "price"                                  # fare in Indian rupees (₹)

# ---------------------------------------------------------------------------
# Retraining policy (the "condition that indicates retraining is required")
# Compared against the model's metrics on the ORIGINAL test set.
# ---------------------------------------------------------------------------
# RETRAIN if ANY performance rule is broken on newly collected *labelled* data:
MAX_R2_DROP = 0.05            # R² falls more than 0.05 below the baseline
MAX_MAPE_INCREASE = 0.05      # mean % error rises by more than 5 percentage points
#   (absolute ₹ error is reported but NOT used as a rule: it grows whenever fares are higher,
#    e.g. last-minute or business-class traffic, even if the model is just as accurate)
# WARNING (data drift) when input distributions shift, even before true prices are known:
PSI_WARNING = 0.10            # 0.10–0.25 = moderate shift
PSI_ALERT = 0.25              # > 0.25 = significant shift
MIN_DRIFTED_FEATURES = 1      # features above PSI_ALERT needed to raise a drift warning
