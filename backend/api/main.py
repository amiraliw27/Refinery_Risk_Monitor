"""
Enterprise FastAPI Application.
Provides all dashboard data, predictions, anomaly detection, and root cause analysis.
"""
import asyncio
import os
import joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
import pathlib

from backend.db.database import SessionLocal, engine, Base
from backend.db import crud, schemas
from backend.services.data_generator import generate_single_record
from backend.services.predictor import predict_unit_risk
from backend.services.predictor_ml import predict_risk_ml, predict_multi_step_confidence
from backend.services.anomaly_detector import detect_anomalies
from backend.services.root_cause_analyzer import get_top_root_causes

Base.metadata.create_all(bind=engine)

# ----------------------------------------------------------------------
# Load classifier only if exists (no crash if missing)
# ----------------------------------------------------------------------
classifier_path = os.path.join("backend", "models", "risk_model_prod.pkl")
risk_classifier = None
if os.path.exists(classifier_path):
    risk_classifier = joblib.load(classifier_path)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

GENERATOR_RUNNING = True

async def continuous_data_generation():
    while GENERATOR_RUNNING:
        db = SessionLocal()
        try:
            generate_single_record(db=db)
        except Exception as e:
            print(f"Data generation error: {e}")
        finally:
            db.close()
        await asyncio.sleep(3)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global GENERATOR_RUNNING
    task = asyncio.create_task(continuous_data_generation())
    yield
    GENERATOR_RUNNING = False
    task.cancel()

app = FastAPI(title="Risk Management Enterprise API", lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = pathlib.Path("frontend/index.html")
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>Dashboard UI missing.</h1>"

@app.get("/api/stats")
def read_stats(db: Session = Depends(get_db)):
    return crud.get_dashboard_stats(db)

@app.get("/api/data")
def read_historical_data(limit: int = 30, db: Session = Depends(get_db)):
    return crud.get_historical_data(db, limit=limit)

@app.get("/api/top-risky")
def read_top_risky(db: Session = Depends(get_db)):
    return crud.get_top_risky_units(db, limit=5)

@app.get("/api/predict/{unit_name}")
def predict_unit(unit_name: str, db: Session = Depends(get_db)):
    pred = predict_unit_risk(db, unit_name)
    return {"unit_name": unit_name, **pred}

@app.get("/api/predict/ml/{unit_name}")
def ml_predict(unit_name: str, db: Session = Depends(get_db)):
    next_val = predict_risk_ml(db, unit_name)
    return {"unit_name": unit_name, "predicted_risk_score": next_val}

@app.get("/api/predict/ml/multi/{unit_name}")
def ml_multi_predict(unit_name: str, db: Session = Depends(get_db)):
    """Multi‑step prediction with confidence intervals."""
    predictions = predict_multi_step_confidence(db, unit_name)
    return {"unit_name": unit_name, "predictions": predictions}

@app.get("/api/status-distribution")
def status_distribution(db: Session = Depends(get_db)):
    return crud.get_status_distribution(db)

@app.get("/api/alerts")
def get_alerts(limit: int = 50, db: Session = Depends(get_db)):
    return crud.get_latest_alerts(db, limit=limit)

@app.get("/api/heatmap")
def get_heatmap(db: Session = Depends(get_db)):
    return crud.get_heatmap_data(db)

@app.get("/api/anomalies/{unit_name}")
def get_anomalies(unit_name: str, limit: int = 30, db: Session = Depends(get_db)):
    records = crud.get_unit_history(db, unit_name, limit=limit)
    records = sorted(records, key=lambda x: x.timestamp)
    scores = [r.risk_score for r in records]
    labels = detect_anomalies(scores)
    return {
        "unit_name": unit_name,
        "timestamps": [r.timestamp.isoformat() for r in records],
        "scores": scores,
        "anomaly": labels
    }

@app.get("/api/root-causes")
def root_causes(db: Session = Depends(get_db)):
    return get_top_root_causes(db)

@app.get("/api/anomaly-rate")
def anomaly_rate(db: Session = Depends(get_db)):
    """
    Calculates the percentage of anomaly points among the records of the last 24 hours.
    """
    recent_scores = crud.get_recent_risk_scores(db, hours=24)
    if not recent_scores:
        return {"anomaly_rate": 0.0}
    labels = detect_anomalies(recent_scores)
    anomaly_count = sum(1 for lbl in labels if lbl == -1)
    rate = (anomaly_count / len(labels)) * 100
    return {"anomaly_rate": round(rate, 2)}

@app.post("/api/classify")
def classify_record(data: schemas.HistoricalDataCreate):
    if risk_classifier is None:
        return {"error": "Classification model not available"}
    import pandas as pd
    features = pd.DataFrame([{
        "temperature": data.temperature or 0,
        "pressure": data.pressure or 0,
        "vibration": data.vibration or 0,
        "risk_score": data.risk_score
    }])
    pred_class = risk_classifier.predict(features)[0]
    proba = risk_classifier.predict_proba(features)[0].max()
    return {"risk_level": int(pred_class), "confidence": round(float(proba), 2)}