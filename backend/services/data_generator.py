"""
Enterprise Data Generator.
Simulates refinery sensors and writes one record every few seconds.
Uses unit names that match the front‑end dashboard.
"""
import random
from sqlalchemy.orm import Session
from backend.db import schemas, crud

# Unit names expected by the dashboard
REFINERY_UNITS = [
    "Distillation Unit A",
    "Cracking Unit B",
    "Desulfurization Unit C",
    "Reforming Unit D",
    "Blending Unit E"
]
ROOT_CAUSES = [
    "Valve Failure",
    "Sensor Drift",
    "Pump Cavitation",
    "Operator Error",
    "Normal"
]

def generate_single_record(db: Session) -> schemas.HistoricalDataResponse:
    """
    Generates one randomised operational record and persists it.
    """
    unit = random.choice(REFINERY_UNITS)
    temperature = random.uniform(100.0, 500.0)
    pressure = random.uniform(10.0, 100.0)
    vibration = random.uniform(0.1, 5.0)

    risk_score = random.uniform(0.0, 100.0)

    if risk_score > 80:
        status = "Critical"
        root_cause = random.choice([c for c in ROOT_CAUSES if c != "Normal"])
    elif risk_score > 50:
        status = "Warning"
        root_cause = random.choice(ROOT_CAUSES)
    else:
        status = "Normal"
        root_cause = "Normal"

    record_in = schemas.HistoricalDataCreate(
        unit_name=unit,
        temperature=temperature,
        pressure=pressure,
        vibration=vibration,
        risk_score=risk_score,
        status=status,
        root_cause=root_cause
    )
    return crud.create_historical_data(db=db, data=record_in)