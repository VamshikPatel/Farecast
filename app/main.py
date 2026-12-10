"""Step 4 – Deployment: FastAPI service + web interface.

Run:  uvicorn app.main:app --reload
Then open http://127.0.0.1:8000  (web UI)  or  http://127.0.0.1:8000/docs  (Swagger UI)
"""
import json
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mlops.config import MODEL_PATH, MONITOR_REPORT
from mlops.predict import load_bundle, predict_records, reload_bundle

STATIC = Path(__file__).parent / "static"



@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError("No trained model found. Run `python run_pipeline.py` first.")
    load_bundle()          # load the joblib model once at startup
    yield


app = FastAPI(title="Flight Fare Prediction API",
              description="Predicts Indian domestic flight fares (₹). Part of an end-to-end MLOps pipeline.",
              version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class FlightInput(BaseModel):
    airline: str = Field(description="e.g. Indigo, Air_India, Vistara, SpiceJet, GO_FIRST, AirAsia")
    source_city: str = Field(description="Delhi, Mumbai, Bangalore, Kolkata, Hyderabad or Chennai")
    destination_city: str
    departure_time: str = Field(description="Early_Morning, Morning, Afternoon, Evening, Night, Late_Night")
    arrival_time: str
    stops: str = Field(description="zero, one or two_or_more")
    travel_class: str = Field(alias="class", description="Economy or Business")
    duration: float = Field(gt=0, le=60, description="Flight duration in hours")
    days_left: int = Field(ge=1, le=60, description="Days between booking and departure")

    model_config = {"populate_by_name": True,
                    "json_schema_extra": {"example": {
                        "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
                        "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
                        "class": "Economy", "duration": 2.17, "days_left": 30}}}

    def record(self) -> dict:
        return self.model_dump(by_alias=True)


class PredictionOut(BaseModel):
    predicted_price: float
    likely_range: list[float]
    warnings: list[str]
    model_version: str


def validate_record(rec: dict) -> dict:
    """Reject categories the model has never seen (lists come from the saved bundle)."""
    cats = load_bundle()["categories"]
    bad = {c: rec[c] for c in cats if rec[c] not in cats[c]}
    if bad:
        raise HTTPException(422, {"invalid_values": bad,
                                  "allowed": {c: cats[c] for c in bad}})
    if rec["source_city"] == rec["destination_city"]:
        raise HTTPException(422, "Source and destination cities must be different")
    return rec


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    b = load_bundle()
    return {"status": "ok", "model_version": b["version"], "model": b["model_name"]}


@app.get("/model/info")
def model_info():
    b = load_bundle()
    return {k: b[k] for k in ("model_name", "version", "trained_at", "features", "categories",
                              "numeric_ranges", "test_metrics", "n_train")}


@app.post("/predict", response_model=PredictionOut)
def predict(flight: FlightInput):
    return predict_records([validate_record(flight.record())])[0]


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(flights: list[FlightInput]):
    if not flights or len(flights) > 1000:
        raise HTTPException(422, "Send between 1 and 1000 flights")
    return predict_records([validate_record(f.record()) for f in flights])


@app.get("/monitoring/report")
def monitoring_report():
    if not MONITOR_REPORT.exists():
        raise HTTPException(404, "No monitoring report yet. Run `python run_pipeline.py`.")
    return json.loads(MONITOR_REPORT.read_text())


@app.post("/monitoring/run")
def monitoring_run():
    """Re-run monitoring now (includes drift on the live prediction log)."""
    from mlops.monitor import run_monitoring
    report = run_monitoring()
    return {"overall_status": report["overall_status"],
            "batches": {n: b["decision"] for n, b in report["batches"].items()},
            "production_log": report.get("production_log")}


@app.post("/model/reload")
def model_reload():
    """Hot-swap the model after retraining without restarting the server."""
    b = reload_bundle()
    return {"reloaded": True, "model_version": b["version"]}
