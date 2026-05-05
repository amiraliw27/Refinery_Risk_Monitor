"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional

class HistoricalDataBase(BaseModel):
    unit_name: str = Field(..., description="Target unit name")
    temperature: Optional[float] = None
    pressure: Optional[float] = None
    vibration: Optional[float] = None
    risk_score: float = Field(..., ge=0, le=100)
    status: str = Field(..., description="Normal, Warning, Critical")
    root_cause: str = Field(..., description="Identified root cause")

class HistoricalDataCreate(HistoricalDataBase):
    """Used when inserting a new record."""
    pass

class HistoricalDataResponse(HistoricalDataBase):
    """Returned to clients, includes auto‑generated fields."""
    id: int
    timestamp: datetime

    class Config:
        from_attributes = True