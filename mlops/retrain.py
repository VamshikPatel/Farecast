"""Step 6 – Automated retraining when the monitoring policy says RETRAIN.

For every batch flagged RETRAIN, its labelled rows are split in half:
  * 50 % are added to the training data,
  * 50 % are kept aside to judge the old and new model fairly.
New rows get a higher sample weight (RECENT_DATA_WEIGHT) so the model adapts to the
current fare level instead of being outvoted by the much larger old dataset.
The new model (challenger) is promoted only if BOTH hold:
  1. it beats the current production model (champion) on the held-out new data, and
  2. it does not degrade on the ORIGINAL test set by more than MAX_MAPE_INCREASE versus the
     reference model. This stops the model from forgetting the original data.
The reference metrics are carried forward unchanged, so every retrain is judged against v1.0.0.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (FEATURES, MAX_MAPE_INCREASE, MODEL_DIR, MODEL_PATH, RANDOM_STATE,
                     RECENT_DATA_WEIGHT, REPORT_DIR, RETRAIN_REPORT, TARGET)
from .data import load_split
from .predict import load_bundle, reload_bundle
from .train import build_bundle, candidate_models, evaluate


def bump(version: str) -> str:
    major, minor, patch = (int(x) for x in version.split("."))
    return f"{major}.{minor + 1}.0"


def retrain_if_needed(monitor_report: dict) -> dict:
    flagged = [n for n, b in monitor_report["batches"].items() if b["decision"]["retrain_required"]]
    if not flagged:
        result = {"retrained": False, "reason": "No batch broke a retraining threshold"}
        RETRAIN_REPORT.write_text(json.dumps(result, indent=2))
        return result

    old = load_bundle()
    add_parts, holdout_parts = [], []
    for name in flagged:
        df = load_split(name)
        add, hold = train_test_split(df, test_size=0.5, random_state=RANDOM_STATE)
        add_parts.append(add)
        holdout_parts.append(hold)
    holdout = pd.concat(holdout_parts)
    old_train = load_split("train")
    new_rows = pd.concat(add_parts, ignore_index=True)
    new_train = pd.concat([old_train, new_rows], ignore_index=True)
    w_new = RECENT_DATA_WEIGHT * len(old_train) / len(new_rows)
    weights = np.r_[np.ones(len(old_train)), np.full(len(new_rows), w_new)]

    print(f"  Retraining on {len(new_train):,} rows: original train + {len(new_rows):,} new "
          f"labelled rows from {', '.join(flagged)} (each new row weighted x{w_new:.1f})")
    name = old["model_name"]
    model = candidate_models()[name]
    model.fit(new_train[FEATURES], new_train[TARGET], reg__sample_weight=weights)

    test_df = load_split("test")
    reference = old.get("reference_test_metrics", old["test_metrics"])
    old_m = evaluate(old["model"], holdout[FEATURES], holdout[TARGET])
    new_m = evaluate(model, holdout[FEATURES], holdout[TARGET])
    new_test = evaluate(model, test_df[FEATURES], test_df[TARGET])
    mape_change = new_test["mape"] - reference["mape"]

    better_on_new = new_m["mae"] < old_m["mae"]
    keeps_original = mape_change <= MAX_MAPE_INCREASE
    promoted = better_on_new and keeps_original
    if not better_on_new:
        why = "new model is not more accurate on the new data"
    elif not keeps_original:
        why = (f"new model is {mape_change:.1%} points worse on the original test set "
               f"(limit {MAX_MAPE_INCREASE:.0%}): it has forgotten the original data")
    else:
        why = "new model is more accurate on the new data and keeps the original test-set accuracy"

    result = {"retrained": True, "triggered_by": flagged, "holdout_rows": int(len(holdout)),
              "old_model": {"version": old["version"], "metrics_on_new_data": old_m},
              "new_model": {"version": bump(old["version"]), "metrics_on_new_data": new_m,
                            "metrics_on_original_test": new_test},
              "reference_test_metrics": reference,
              "promoted": promoted, "decision_reason": why}

    if promoted:
        new_version = bump(old["version"])
        # test_metrics = new model on the ORIGINAL test set; reference_test_metrics stays fixed
        bundle = build_bundle(model, name, new_train, new_test, new_version,
                              {"recent_data_weight": RECENT_DATA_WEIGHT, "previous_version": old["version"],
                               "reference_test_metrics": reference,
                               "retrained_because": [monitor_report["batches"][n]["decision"]["reasons"]
                                                     for n in flagged]})
        joblib.dump(bundle, MODEL_DIR / f"model_v{new_version}.joblib", compress=3)
        joblib.dump(bundle, MODEL_PATH, compress=3)
        reload_bundle()

    RETRAIN_REPORT.write_text(json.dumps(result, indent=2))
    plot_retraining(result)
    return result


def plot_retraining(r: dict, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or REPORT_DIR / "retraining_comparison.png"
    o, n = r["old_model"], r["new_model"]
    labels = [f"Old model v{o['version']}", f"Retrained v{n['version']}"]
    mo, mn = o["metrics_on_new_data"], n["metrics_on_new_data"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, title, fmt in ((axes[0], "mae", "MAE (₹, lower is better)", "₹{:,.0f}"),
                                (axes[1], "mape", "MAPE (lower is better)", "{:.1%}"),
                                (axes[2], "r2", "R² (higher is better)", "{:.3f}")):
        vals = [mo[key], mn[key]]
        ax.bar(labels, vals, color=["#9aa5b1", "#2a9d8f"])
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
        if key == "r2":
            ax.set_ylim(min(vals) - 0.05, 1)
    fig.suptitle(f"Retraining result on {r['holdout_rows']:,} held-out rows of new data – "
                 f"{'PROMOTED' if r['promoted'] else 'NOT promoted'}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def print_result(r: dict):
    if not r["retrained"]:
        print(f"  {r['reason']}")
        return
    o, n = r["old_model"], r["new_model"]
    print(f"  Evaluated on {r['holdout_rows']:,} held-out rows of the new data:")
    print(f"  {'':16s}{'MAE ₹':>9s}{'R²':>8s}{'MAPE':>8s}")
    for label, m in ((f"old v{o['version']}", o["metrics_on_new_data"]),
                     (f"new v{n['version']}", n["metrics_on_new_data"])):
        print(f"  {label:16s}{m['mae']:9,.0f}{m['r2']:8.4f}{m['mape']:8.2%}")
    print(f"  -> {'PROMOTED new model to production' if r['promoted'] else 'Kept old model'}: {r['decision_reason']}")
