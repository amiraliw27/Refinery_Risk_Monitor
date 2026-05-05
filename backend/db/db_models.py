"""
SQLAlchemy ORM model for HistoricalData.
Uses the shared Base from database.py to avoid table duplication.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime
from backend.db.database import Base
import datetime

class HistoricalData(Base):
    __tablename__ = "historical_data"

    id = Column(Integer, primary_key=True, index=True)
    unit_name = Column(String, index=True, nullable=False)
    risk_score = Column(Float, default=0.0)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="Normal")
    root_cause = Column(String, default="Normal")
    temperature = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    vibration = Column(Float, nullable=True)