"""Step 5 – Model monitoring.

Compares the production model on
  (a) the ORIGINAL test set (baseline), and
  (b) each batch of NEWLY COLLECTED, labelled fares,
checks every input feature for drift with the Population Stability Index (PSI),
and applies the retraining policy from config.py.

Decision levels
  OK       – performance within tolerance, no significant input drift
  WARNING  – inputs drifted (PSI) but accuracy still acceptable: watch closely
  RETRAIN  – a performance rule is broken -> retraining is required
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import (CATEGORICAL, FEATURES, MAX_MAPE_INCREASE, MAX_R2_DROP,
                     MIN_DRIFTED_FEATURES, MONITOR_REPORT, NUMERIC, PREDICTION_LOG, PSI_ALERT,
                     PSI_WARNING, REPORT_DIR, TARGET)
from .data import load_split
from .predict import load_bundle
from .train import evaluate

BATCHES = ("new_batch_1", "new_batch_2", "new_batch_3")
BATCH_LABELS = {"new_batch_1": "Batch 1 – normal bookings",
                "new_batch_2": "Batch 2 – last-minute bookings",
                "new_batch_3": "Batch 3 – after fare hike"}


# ------------------------------------------------------------------ drift ----
def _psi(ref_pct, cur_pct) -> float:
    ref_pct, cur_pct = np.clip(ref_pct, 1e-4, None), np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_numeric(reference, current, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return _psi(np.histogram(reference, edges)[0] / len(reference),
                np.histogram(current, edges)[0] / len(current))


def psi_categorical(reference, current) -> float:
    cats = sorted(set(reference) | set(current))
    ref = pd.Series(reference).value_counts(normalize=True).reindex(cats, fill_value=0).values
    cur = pd.Series(current).value_counts(normalize=True).reindex(cats, fill_value=0).values
    return _psi(ref, cur)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    scores = {}
    for f in NUMERIC:
        scores[f] = round(psi_numeric(reference[f].values, current[f].values), 4)
    for f in CATEGORICAL:
        scores[f] = round(psi_categorical(reference[f].values, current[f].values), 4)
    alert = [f for f, v in scores.items() if v > PSI_ALERT]
    warn = [f for f, v in scores.items() if PSI_WARNING < v <= PSI_ALERT]
    return {"psi": scores, "features_alert": alert, "features_warning": warn,
            "drift_detected": len(alert) >= MIN_DRIFTED_FEATURES}


# ------------------------------------------------------------ decision ----
def retraining_decision(baseline: dict, current: dict, drift: dict) -> dict:
    reasons = []
    r2_drop = baseline["r2"] - current["r2"]
    mape_rise = current["mape"] - baseline["mape"]
    mae_rise = current["mae"] / baseline["mae"] - 1
    if r2_drop > MAX_R2_DROP:
        reasons.append(f"R² fell by {r2_drop:.3f} (limit {MAX_R2_DROP})")
    if mape_rise > MAX_MAPE_INCREASE:
        reasons.append(f"MAPE rose by {mape_rise:.1%} points (limit {MAX_MAPE_INCREASE:.0%})")

    if reasons:
        status = "RETRAIN"
    elif drift["drift_detected"]:
        status = "WARNING"
        reasons.append(f"Input drift in {', '.join(drift['features_alert'])} (PSI > {PSI_ALERT}); "
                       "accuracy still within limits – monitor closely")
    else:
        status = "OK"
        reasons.append("Performance within tolerance and no significant drift")
    return {"status": status, "retrain_required": status == "RETRAIN", "reasons": reasons,
            "r2_drop": round(r2_drop, 4), "mape_increase": round(mape_rise, 4),
            "mae_increase_pct": round(mae_rise, 4)}


# --------------------------------------------------------------- run ----
def run_monitoring(batches=BATCHES, save_plot: bool = True) -> dict:
    bundle = load_bundle()
    model = bundle["model"]
    reference = pd.DataFrame(bundle["reference_data"])

    # Baseline = the ORIGINAL test-set metrics, carried through every retrain unchanged, so all
    # batches are always compared against the same reference
    baseline = bundle.get("reference_test_metrics", bundle["test_metrics"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"name": bundle["model_name"], "version": bundle["version"],
                  "trained_at": bundle["trained_at"]},
        "thresholds": {"max_r2_drop": MAX_R2_DROP, "max_mape_increase": MAX_MAPE_INCREASE,
                       "psi_warning": PSI_WARNING,
                       "psi_alert": PSI_ALERT, "min_drifted_features": MIN_DRIFTED_FEATURES},
        "baseline_test": baseline,
        "batches": {},
    }
    for name in batches:
        df = load_split(name)
        metrics = evaluate(model, df[FEATURES], df[TARGET])
        drift = drift_report(reference, df)
        report["batches"][name] = {"label": BATCH_LABELS.get(name, name), "metrics": metrics,
                                   "drift": drift,
                                   "decision": retraining_decision(baseline, metrics, drift)}

    # Live API traffic has no true price yet, so only input drift can be checked
    if PREDICTION_LOG.exists():
        logged = pd.read_csv(PREDICTION_LOG)
        entry = {"n_requests": int(len(logged))}
        if len(logged) >= 30:
            entry["drift"] = drift_report(reference, logged)
        else:
            entry["note"] = "At least 30 logged requests are needed for a drift check"
        report["production_log"] = entry

    statuses = [b["decision"]["status"] for b in report["batches"].values()]
    report["overall_status"] = ("RETRAIN" if "RETRAIN" in statuses
                                else "WARNING" if "WARNING" in statuses else "OK")
    MONITOR_REPORT.write_text(json.dumps(report, indent=2))
    if save_plot:
        plot_report(report)
    return report


def plot_report(report: dict, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or REPORT_DIR / "monitoring_dashboard.png"
    names = ["Baseline test"] + [b["label"].split(" – ")[0] for b in report["batches"].values()]
    metrics = [report["baseline_test"]] + [b["metrics"] for b in report["batches"].values()]
    status = ["BASELINE"] + [b["decision"]["status"] for b in report["batches"].values()]
    col = {"BASELINE": "#457b9d", "OK": "#2a9d8f", "WARNING": "#e9a23b", "RETRAIN": "#d62828"}
    colors = [col[s] for s in status]
    th = report["thresholds"]
    base = report["baseline_test"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    ax = axes[0]
    ax.bar(names, [m["r2"] for m in metrics], color=colors)
    ax.axhline(base["r2"] - th["max_r2_drop"], ls="--", color="#d62828", lw=1)
    ax.text(len(names) - 0.5, base["r2"] - th["max_r2_drop"], " retrain line", color="#d62828",
            va="bottom", ha="right", fontsize=8)
    lo = min(m["r2"] for m in metrics)
    ax.set_ylim(max(0, lo - 0.05), 1.0)
    ax.set_title("R² (higher is better)")

    ax = axes[1]
    ax.bar(names, [m["mape"] * 100 for m in metrics], color=colors)
    ax.axhline((base["mape"] + th["max_mape_increase"]) * 100, ls="--", color="#d62828", lw=1)
    ax.set_title("MAPE % (lower is better)")
    ax.set_ylim(0, max(m["mape"] for m in metrics) * 100 * 1.25)
    for i, m in enumerate(metrics):
        ax.text(i, m["mape"] * 100, f"{m['mape']:.1%}\n{status[i]}", ha="center", va="bottom",
                fontsize=8)

    ax = axes[2]
    feats = NUMERIC + CATEGORICAL
    y = np.arange(len(feats))
    h = 0.8 / len(report["batches"])
    for i, b in enumerate(report["batches"].values()):
        ax.barh(y + i * h - 0.4 + h / 2, [b["drift"]["psi"][f] for f in feats], h,
                label=b["label"].split(" – ")[0])
    ax.axvline(th["psi_alert"], ls="--", color="#d62828", label="PSI alert")
    ax.axvline(th["psi_warning"], ls=":", color="#e9a23b", label="PSI warning")
    ax.set_yticks(y, feats)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_title("Input drift per feature (PSI)")
    ax.legend(fontsize=8, loc="lower right")
    for a in axes[:2]:
        a.tick_params(axis="x", labelsize=8)
        a.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Flight-fare model v{report['model']['version']} – monitoring – overall status: "
                 f"{report['overall_status']}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def print_report(report: dict):
    b = report["baseline_test"]
    print(f"\n  Model {report['model']['name']} v{report['model']['version']}")
    print(f"  {'Dataset':34s}{'MAE ₹':>9s}{'R²':>8s}{'MAPE':>8s}  Status")
    print(f"  {'Baseline (model test data)':34s}{b['mae']:9,.0f}{b['r2']:8.4f}{b['mape']:8.2%}  BASELINE")
    for r in report["batches"].values():
        m = r["metrics"]
        print(f"  {r['label']:34s}{m['mae']:9,.0f}{m['r2']:8.4f}{m['mape']:8.2%}  "
              f"{r['decision']['status']}")
        for reason in r["decision"]["reasons"]:
            print(f"  {'':36s}- {reason}")
    print(f"\n  OVERALL STATUS: {report['overall_status']}")


if __name__ == "__main__":
    print_report(run_monitoring())
