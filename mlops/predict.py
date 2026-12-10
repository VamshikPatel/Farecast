"""Step 3 – Load the saved model with joblib and predict on new input data.

Used from the command line and by the FastAPI service. Every API prediction is appended
to logs/predictions.csv so live inputs can be checked for drift later.
"""
import csv
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import pandas as pd

from .config import CATEGORICAL, FEATURES, MODEL_PATH, NUMERIC, PREDICTION_LOG


@lru_cache(maxsize=1)
def load_bundle(path: str = str(MODEL_PATH)) -> dict:
    return joblib.load(path)


def reload_bundle() -> dict:
    load_bundle.cache_clear()
    return load_bundle()


def input_warnings(record: dict, bundle: dict) -> list:
    """Values never seen during training – a per-request drift hint."""
    warnings = []
    for c in CATEGORICAL:
        if record[c] not in bundle["categories"][c]:
            warnings.append(f"{c}='{record[c]}' was not seen in training")
    for c in NUMERIC:
        r = bundle["numeric_ranges"][c]
        if not r["min"] <= record[c] <= r["max"]:
            warnings.append(f"{c}={record[c]} outside training range {r['min']:g}–{r['max']:g}")
    if record["source_city"] == record["destination_city"]:
        warnings.append("source and destination are the same city")
    return warnings


def predict_records(records: list[dict], log: bool = True) -> list[dict]:
    bundle = load_bundle()
    X = pd.DataFrame(records)[FEATURES]
    prices = bundle["model"].predict(X)
    mape = bundle["test_metrics"]["mape"]
    results = []
    for rec, p in zip(records, prices):
        p = float(p)
        results.append({
            "predicted_price": round(p, 0),
            "likely_range": [round(p * (1 - mape), -1), round(p * (1 + mape), -1)],
            "warnings": input_warnings(rec, bundle),
            "model_version": bundle["version"],
        })
    if log:
        _log(records, results)
    return results


def _log(records, results):
    try:
        PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        new_file = not PREDICTION_LOG.exists()
        with open(PREDICTION_LOG, "a", newline="") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["timestamp", *FEATURES, "predicted_price", "model_version"])
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for rec, res in zip(records, results):
                w.writerow([ts, *[rec[f] for f in FEATURES], res["predicted_price"], res["model_version"]])
    except OSError:
        pass


SAMPLE_FLIGHTS = [
    {"airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
     "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
     "class": "Economy", "duration": 2.17, "days_left": 30},
    {"airline": "Indigo", "source_city": "Bangalore", "destination_city": "Kolkata",
     "departure_time": "Evening", "arrival_time": "Night", "stops": "one",
     "class": "Economy", "duration": 5.5, "days_left": 2},
    {"airline": "Air_India", "source_city": "Chennai", "destination_city": "Delhi",
     "departure_time": "Early_Morning", "arrival_time": "Morning", "stops": "zero",
     "class": "Business", "duration": 2.75, "days_left": 15},
]

if __name__ == "__main__":
    b = load_bundle()
    print(f"Loaded {b['model_name']} v{b['version']} (trained {b['trained_at']}) with joblib")
    for s, r in zip(SAMPLE_FLIGHTS, predict_records(SAMPLE_FLIGHTS, log=False)):
        print(f"  {s['airline']:10s} {s['source_city']:>9s} -> {s['destination_city']:9s} "
              f"{s['class']:8s} {s['days_left']:2d} days left  ->  ₹{r['predicted_price']:,.0f}")
