"""
Simple linear regression predictor (fallback when ML model is unavailable).
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from backend.db.crud import get_unit_history

def predict_unit_risk(db, unit_name: str, history_limit: int = 20, predict_steps: int = 6):
    """
    Fits a linear regression on the unit's recent risk history
    and projects the next `predict_steps` values.
    """
    records = get_unit_history(db, unit_name, limit=history_limit)
    if len(records) < 3:
        return {"actual_scores": [], "predicted_scores": []}

    # Sort oldest first
    records = sorted(records, key=lambda x: x.timestamp)
    X = np.array(range(len(records))).reshape(-1, 1)
    y = np.array([r.risk_score for r in records])

    model = LinearRegression()
    model.fit(X, y)

    last_idx = len(records) - 1
    future_idx = np.array(range(last_idx + 1, last_idx + 1 + predict_steps)).reshape(-1, 1)
    predicted = model.predict(future_idx).tolist()

    return {
        "actual_scores": y.tolist(),
        "predicted_scores": predicted
    }