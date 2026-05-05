"""
Root Cause Analysis service.
Counts the most frequent root causes among high‑risk events.
"""
from sqlalchemy.orm import Session
from backend.db.db_models import HistoricalData

def get_top_root_causes(db: Session, limit=3):
    """
    Aggregates root_cause values from Warning/Critical records
    and returns the top `limit` causes.
    """
    high_risk = db.query(HistoricalData).filter(
        HistoricalData.status.in_(["Critical", "Warning"])
    ).all()

    cause_counter = {}
    for record in high_risk:
        cause = record.root_cause or "Unknown"
        cause_counter[cause] = cause_counter.get(cause, 0) + 1

    sorted_causes = sorted(cause_counter.items(), key=lambda x: x[1], reverse=True)
    return [{"cause": cause, "count": count} for cause, count in sorted_causes[:limit]]