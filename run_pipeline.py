"""Run the whole MLOps pipeline end to end.

    python run_pipeline.py              # prepare data -> train -> load & predict -> monitor -> retrain
    python run_pipeline.py --download   # first download the dataset with the Kaggle CLI
    python run_pipeline.py --no-retrain # stop after monitoring

Then serve the model:  uvicorn app.main:app --reload   ->  http://127.0.0.1:8000
"""
import argparse


def banner(text):
    print(f"\n{'=' * 72}\n {text}\n{'=' * 72}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download the dataset via Kaggle CLI")
    ap.add_argument("--no-retrain", action="store_true")
    args = ap.parse_args()

    from mlops import data
    if args.download:
        banner("STEP 0  Download dataset (Kaggle)")
        data.download_dataset()

    from mlops.train import train
    banner("STEP 1-2  Ingest + validate data, train and save model with joblib")
    train(version="1.0.0")

    from mlops.predict import SAMPLE_FLIGHTS, predict_records, reload_bundle
    banner("STEP 3  Load saved model (joblib) and predict on new inputs")
    b = reload_bundle()
    print(f"  Loaded {b['model_name']} v{b['version']}")
    for s, r in zip(SAMPLE_FLIGHTS, predict_records(SAMPLE_FLIGHTS, log=False)):
        print(f"  {s['airline']:10s} {s['source_city']:>9s} -> {s['destination_city']:9s} "
              f"{s['class']:8s} {s['days_left']:2d} days left  ->  ₹{r['predicted_price']:,.0f}")

    from mlops.monitor import print_report, run_monitoring
    banner("STEP 5  Monitoring: original test set vs newly collected data")
    report = run_monitoring()
    print_report(report)
    print("  Report  -> reports/monitoring_report.json")
    print("  Chart   -> reports/monitoring_dashboard.png")

    if args.no_retrain:
        return
    from mlops.retrain import print_result, retrain_if_needed
    banner("STEP 6  Retraining check (champion vs challenger)")
    result = retrain_if_needed(report)
    print_result(result)

    if result.get("retrained"):
        print("  Chart   -> reports/retraining_comparison.png")
    if result.get("promoted"):
        print("  The API serves the promoted model on next start (or POST /model/reload).")

    print("\nDone. Start the API with:  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
