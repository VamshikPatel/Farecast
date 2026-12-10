"""Step 2 – Model training, evaluation and persistence with joblib.

Two candidate regressors are compared with 3-fold cross-validation; the best is refit on
the full training set, evaluated on the untouched test set and saved – together with its
metadata (version, metrics, allowed categories, training distribution) – in ONE joblib file.
Prices are modelled on a log scale (fares are right-skewed: ₹1,100 to ₹1,20,000+).
"""
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CATEGORICAL, FEATURES, MODEL_DIR, MODEL_PATH, NUMERIC, RANDOM_STATE, TARGET
from .data import load_split, prepare_data


def _log_target(regressor):
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def candidate_models() -> dict:
    linear = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC)])),
        ("reg", Ridge(alpha=1.0)),
    ])
    boosting = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             CATEGORICAL),
            ("num", "passthrough", NUMERIC)], verbose_feature_names_out=False)),
        ("reg", HistGradientBoostingRegressor(
            categorical_features=list(range(len(CATEGORICAL))),
            max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=RANDOM_STATE)),
    ])
    return {"ridge_regression": _log_target(linear),
            "hist_gradient_boosting": _log_target(boosting)}


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = model.predict(X)
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
        "r2": round(float(r2_score(y, pred)), 4),
        "mape": round(float(mean_absolute_percentage_error(y, pred)), 4),
        "mean_price": round(float(np.mean(y)), 2),
        "n_samples": int(len(y)),
    }


def build_bundle(model, name, train_df, test_metrics, version, extra=None) -> dict:
    """Everything the API and the monitor need travels inside the joblib file."""
    reference = train_df[FEATURES].sample(min(20000, len(train_df)), random_state=RANDOM_STATE)
    bundle = {
        "model": model,
        "model_name": name,
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "categories": {c: sorted(train_df[c].unique().tolist()) for c in CATEGORICAL},
        "numeric_ranges": {c: {"min": float(train_df[c].min()), "max": float(train_df[c].max())}
                           for c in NUMERIC},
        "test_metrics": test_metrics,                          # baseline for monitoring
        "reference_data": reference.to_dict(orient="list"),   # training distribution (PSI)
        "n_train": int(len(train_df)),
    }
    if extra:
        bundle.update(extra)
    return bundle


def fit_and_select(train_df: pd.DataFrame):
    X, y = train_df[FEATURES], train_df[TARGET]
    sub = train_df.sample(min(50000, len(train_df)), random_state=RANDOM_STATE)
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}
    for name, model in candidate_models().items():
        s = cross_val_score(model, sub[FEATURES], sub[TARGET], cv=cv, scoring="r2")
        cv_scores[name] = round(float(s.mean()), 4)
        print(f"  CV R²  {name:24s} {s.mean():.4f} ± {s.std():.4f}")
    best_name = max(cv_scores, key=cv_scores.get)
    best = candidate_models()[best_name].fit(X, y)
    return best_name, best, cv_scores


def train(version: str = "1.0.0", rebuild_splits: bool = True) -> dict:
    if rebuild_splits:
        prepare_data()
    train_df, test_df = load_split("train"), load_split("test")
    best_name, best, cv_scores = fit_and_select(train_df)
    test_metrics = evaluate(best, test_df[FEATURES], test_df[TARGET])
    print(f"  Selected model : {best_name}")
    print(f"  Test metrics   : MAE ₹{test_metrics['mae']:,.0f} | RMSE ₹{test_metrics['rmse']:,.0f} | "
          f"R² {test_metrics['r2']:.4f} | MAPE {test_metrics['mape']:.2%}")

    bundle = build_bundle(best, best_name, train_df, test_metrics, version, {"cv_r2": cv_scores})
    joblib.dump(bundle, MODEL_PATH, compress=3)
    joblib.dump(bundle, MODEL_DIR / f"model_v{version}.joblib", compress=3)   # versioned copy
    print(f"  Saved with joblib -> {MODEL_PATH.relative_to(MODEL_DIR.parent)}")
    return bundle


if __name__ == "__main__":
    train()
