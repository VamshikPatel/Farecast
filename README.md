# End-to-End MLOps Pipeline – Indian Flight Fare Prediction

Predicts the price (₹) of a one-way domestic flight between India's six metro cities, then
deploys, monitors and retrains the model automatically.

| Stage | What happens | Code |
|---|---|---|
| 1. Data | Load real dataset, validate, split into train / test / 3 batches of "new" data | `mlops/data.py` |
| 2. Train | Compare Ridge vs HistGradientBoosting (cross-validation), pick best, evaluate on test set | `mlops/train.py` |
| 3. Save / load | Model + metadata saved as **one joblib bundle**, reloaded to predict new inputs | `mlops/train.py`, `mlops/predict.py` |
| 4. Deploy | **FastAPI** REST API + web form at `/` | `app/main.py`, `app/static/index.html` |
| 5. Monitor | Test-set vs new-data performance, PSI drift per feature, OK / WARNING / RETRAIN | `mlops/monitor.py` |
| 6. Retrain | Triggered automatically, champion-vs-challenger, promote only if better | `mlops/retrain.py` |

## Dataset

**Flight Price Prediction** – Shubham Bathwal, Kaggle (2022).
300,153 real fares scraped from EaseMyTrip (Feb–Mar 2022) for Delhi, Mumbai, Bangalore,
Kolkata, Hyderabad and Chennai.

Features: `airline`, `source_city`, `destination_city`, `departure_time`, `arrival_time`,
`stops`, `class`, `duration` (hours), `days_left` (days between booking and flight).
Target: `price` (₹).

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

1. **Get the data.** Download `Clean_Dataset.csv` from
   https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction and put it in
   `data/raw/`. If the Kaggle CLI is set up, `python run_pipeline.py --download` does this for you.
2. **Run the pipeline** (data → train → save → load & predict → monitor → retrain):
   ```bash
   python run_pipeline.py
   ```
3. **Start the API and web UI:**
   ```bash
   uvicorn app.main:app --reload
   ```
   - Web interface: http://127.0.0.1:8000
   - Interactive API docs (Swagger): http://127.0.0.1:8000/docs

Each module can also be run on its own, e.g. `python -m mlops.train`, `python -m mlops.predict`,
`python -m mlops.monitor`.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web form |
| GET | `/health` | Liveness + model version |
| GET | `/model/info` | Model name, version, metrics, allowed values |
| POST | `/predict` | Predict one flight |
| POST | `/predict/batch` | Predict up to 1,000 flights |
| GET | `/monitoring/report` | Latest monitoring report |
| POST | `/monitoring/run` | Re-run monitoring now (also checks drift on live requests) |
| POST | `/model/reload` | Load a newly promoted model without restarting |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"airline\":\"Vistara\",\"source_city\":\"Delhi\",\"destination_city\":\"Mumbai\",\"departure_time\":\"Morning\",\"arrival_time\":\"Afternoon\",\"stops\":\"zero\",\"class\":\"Economy\",\"duration\":2.17,\"days_left\":30}"
```

Every prediction is appended to `logs/predictions.csv`. These are the newly collected live
inputs, and they are checked for drift once 30 or more have been logged.

## Monitoring: the new-data scenarios

| Batch | What it represents | Kind of change |
|---|---|---|
| Batch 1 – normal bookings | Unseen real fares, same booking pattern as training | none (control) |
| Batch 2 – last-minute bookings | Unseen real fares booked ≤ 10 days before departure | **covariate drift**: inputs shift |
| Batch 3 – after fare hike | Unseen real routes, fares raised 15–30 % (e.g. a jet-fuel surcharge) | **concept drift**: same inputs now cost more |

Batch 3's price increase is simulated. The dataset covers only one scrape period, so a fare
change had to be applied to real rows to show a concept-drift case.

## Retraining condition (thresholds in `mlops/config.py`)

Each new labelled batch is compared with the model's baseline metrics on the test set.

**RETRAIN** if **any** of the following is true:
- R² drops by more than **0.05**
- MAPE (mean % error) rises by more than **5 percentage points**

**WARNING** (watch, don't retrain yet) if the Population Stability Index of any feature is
**> 0.25**, but performance is still within limits.

**OK** otherwise.

The absolute ₹ error (MAE) is reported but is not a retraining rule. It rises whenever fares
are higher, for example with last-minute or business-class traffic, even when the model is
just as accurate in percentage terms.

PSI guide: < 0.10 stable · 0.10–0.25 moderate shift · > 0.25 significant shift.

### What retraining does
1. Takes the batches flagged RETRAIN and splits each in half: 50 % for training, 50 % held out.
2. Adds the training half to the original training data. New rows get a higher sample weight
   (new data counts 3× as much as all old data combined), so the model learns the current fare level.
3. Compares old vs new model on the held-out half. The new model is **promoted only if its MAE
   is lower**. It is saved as `models/model_v1.1.0.joblib` and becomes `models/model.joblib`.
4. The running API switches to it on `POST /model/reload` or at the next start.

## Outputs

| File | Content |
|---|---|
| `models/model.joblib` | Production model bundle (model + metadata) |
| `models/model_v*.joblib` | Every version, for rollback |
| `reports/monitoring_report.json` | Full metrics, PSI per feature, decision + reasons |
| `reports/monitoring_dashboard.png` | Performance + drift chart |
| `reports/retraining_report.json`, `retraining_comparison.png` | Old vs new model on new data |
| `logs/predictions.csv` | Every API request (live data for drift checks) |

## Project structure

```
mlops-pipeline/
├── run_pipeline.py          # runs every stage in order
├── requirements.txt
├── mlops/
│   ├── config.py            # paths, features, THRESHOLDS
│   ├── data.py              # ingestion, validation, splits, drift scenarios
│   ├── train.py             # model selection, evaluation, joblib save
│   ├── predict.py           # joblib load, prediction, request logging
│   ├── monitor.py           # metrics comparison, PSI drift, retrain decision
│   └── retrain.py           # weighted retraining, champion vs challenger
├── app/
│   ├── main.py              # FastAPI service
│   └── static/index.html    # web interface
├── data/raw/                # put Clean_Dataset.csv here
├── models/  reports/  logs/ # created when you run the pipeline
```
