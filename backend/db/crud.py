"""
Enterprise CRUD Operations.
Handles database interactions, aggregations, and analytics queries.
"""
from sqlalchemy.orm import Session
from sqlalchemy import desc, func, distinct
from backend.db import db_models, schemas

def get_dashboard_stats(db: Session):
    """
    Calculates executive KPIs:
    total records, critical alerts, average risk, and distinct units.
    """
    total_records = db.query(db_models.HistoricalData).count()
    critical_alerts = db.query(db_models.HistoricalData).filter(
        db_models.HistoricalData.status == "Critical"
    ).count()
    avg_risk = db.query(func.avg(db_models.HistoricalData.risk_score)).scalar() or 0.0
    total_units = db.query(func.count(distinct(db_models.HistoricalData.unit_name))).scalar() or 0

    return {
        "total_records": total_records,
        "critical_alerts": critical_alerts,
        "average_risk": round(avg_risk, 2),
        "total_units": total_units
    }

def get_historical_data(db: Session, limit: int = 100):
    """Retrieves the most recent records for trend charts."""
    return db.query(db_models.HistoricalData).order_by(
        desc(db_models.HistoricalData.timestamp)
    ).limit(limit).all()

def get_top_risky_units(db: Session, limit: int = 5):
    """
    Returns the top‑N units with the highest current risk_score.
    Group by unit_name and pick the latest timestamp per unit.
    """
    subq = db.query(
        db_models.HistoricalData.unit_name,
        func.max(db_models.HistoricalData.timestamp).label("max_ts")
    ).group_by(db_models.HistoricalData.unit_name).subquery()

    latest = db.query(db_models.HistoricalData).join(
        subq,
        (db_models.HistoricalData.unit_name == subq.c.unit_name) &
        (db_models.HistoricalData.timestamp == subq.c.max_ts)
    ).order_by(desc(db_models.HistoricalData.risk_score)).limit(limit).all()
    return latest

def get_unit_history(db: Session, unit_name: str, limit: int = 20):
    """Fetches chronological history for a specific unit (newest first)."""
    return db.query(db_models.HistoricalData).filter(
        db_models.HistoricalData.unit_name == unit_name
    ).order_by(desc(db_models.HistoricalData.timestamp)).limit(limit).all()

def get_status_distribution(db: Session):
    """Counts records by operational status."""
    normal = db.query(db_models.HistoricalData).filter(db_models.HistoricalData.status == "Normal").count()
    warning = db.query(db_models.HistoricalData).filter(db_models.HistoricalData.status == "Warning").count()
    critical = db.query(db_models.HistoricalData).filter(db_models.HistoricalData.status == "Critical").count()
    return {"Normal": normal, "Warning": warning, "Critical": critical}

def get_latest_alerts(db: Session, limit: int = 10):
    """Retrieves the most recent Warning/Critical records for the alerts panel."""
    return db.query(db_models.HistoricalData).filter(
        db_models.HistoricalData.status.in_(["Warning", "Critical"])
    ).order_by(desc(db_models.HistoricalData.timestamp)).limit(limit).all()

def get_heatmap_data(db: Session):
    """Returns the latest risk score for every distinct unit (for the heatmap)."""
    units = db.query(distinct(db_models.HistoricalData.unit_name)).all()
    unit_names = [u[0] for u in units]
    heatmap = []
    for unit in unit_names:
        latest = db.query(db_models.HistoricalData).filter(
            db_models.HistoricalData.unit_name == unit
        ).order_by(desc(db_models.HistoricalData.timestamp)).first()
        if latest:
            heatmap.append({
                "unit_name": unit,
                "risk_score": latest.risk_score,
                "status": latest.status
            })
    return heatmap

def create_historical_data(db: Session, data: schemas.HistoricalDataCreate):
    """Inserts a new operational record."""
    db_record = db_models.HistoricalData(**data.model_dump())
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record


from sqlalchemy import func
from datetime import datetime, timedelta

def get_recent_risk_scores(db: Session, hours: int = 24):
    """
    Returns risk_score values from the last `hours` hours, ordered by time ascending.
    Used for anomaly rate calculation and real‑time statistics.
    """
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    records = db.query(db_models.HistoricalData.risk_score).filter(
        db_models.HistoricalData.timestamp >= cutoff
    ).order_by(db_models.HistoricalData.timestamp.asc()).all()
    return [r[0] for r in records]