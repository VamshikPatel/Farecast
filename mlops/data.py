"""Step 1 – Data ingestion, validation and splitting.

Splits produced from the real dataset:
  * train.csv        – fits the model
  * test.csv         – original hold-out test set (the performance baseline)
  * new_batch_1.csv  – newly collected fares, same booking pattern as training
                       (expected status: OK)
  * new_batch_2.csv  – newly collected fares dominated by LAST-MINUTE bookings
                       (≤ 10 days before departure, real rows) -> covariate drift
  * new_batch_3.csv  – newly collected fares after an airline FARE HIKE: real rows whose
                       prices rise 15–30 % (e.g. a jet-fuel surcharge, as Indian carriers
                       added in 2022) -> concept drift, the same inputs now cost more
"""
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (DATA_DIR, RAW_CSV, RAW_DIR, KAGGLE_DATASET, FEATURES, CATEGORICAL,
                     NUMERIC, TARGET, RANDOM_STATE)

BATCH_SIZE = 5000


def download_dataset():
    """Optional: download with the Kaggle CLI (needs ~/.kaggle/kaggle.json)."""
    subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                    "-p", str(RAW_DIR), "--unzip"], check=True)


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"\n  Dataset not found at {RAW_CSV}\n"
            "  Download Clean_Dataset.csv from\n"
            "  https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction\n"
            "  and copy it into data/raw/  (or run: python run_pipeline.py --download)")
    df = pd.read_csv(RAW_CSV)
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed") or c == "flight"],
                 errors="ignore")
    return validate(df)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Basic data-quality gate before anything is trained."""
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    before = len(df)
    df = df.dropna(subset=FEATURES + [TARGET]).drop_duplicates()
    df = df[(df[TARGET] > 0) & (df["duration"] > 0) & (df["days_left"] >= 1)]
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    for c in NUMERIC + [TARGET]:
        df[c] = pd.to_numeric(df[c])
    print(f"  Validation: {before:,} rows -> {len(df):,} clean rows")
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def simulate_fare_hike(df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Concept drift: same routes and booking times, but fares 15–30 % higher."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d[TARGET] = (d[TARGET] * rng.uniform(1.15, 1.30, len(d))).round()
    return d


def prepare_data() -> dict:
    df = load_raw()
    # 70 % "historical" data for model development, 30 % reserved as "future" traffic
    hist, future = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)
    train, test = train_test_split(hist, test_size=0.20, random_state=RANDOM_STATE)

    future = future.sample(frac=1, random_state=RANDOM_STATE)
    batch1 = future.iloc[:BATCH_SIZE]
    batch3 = simulate_fare_hike(future.iloc[BATCH_SIZE:2 * BATCH_SIZE])   # same input mix, new prices
    rest = future.iloc[2 * BATCH_SIZE:]
    batch2 = rest[rest["days_left"] <= 10].iloc[:BATCH_SIZE]             # real last-minute rows

    splits = {"train": train, "test": test, "new_batch_1": batch1,
              "new_batch_2": batch2, "new_batch_3": batch3}
    for name, part in splits.items():
        part.reset_index(drop=True).to_csv(DATA_DIR / f"{name}.csv", index=False)
    return splits


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv")


if __name__ == "__main__":
    for name, part in prepare_data().items():
        print(f"  {name:12s} rows={len(part):7,d}  median fare=₹{part[TARGET].median():,.0f}  "
              f"median days_left={part['days_left'].median():.0f}")
