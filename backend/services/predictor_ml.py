"""
Machine‑learning predictor with multi‑step forecasting and confidence bands.
Uses the pre‑trained RandomForestRegressor for iterative prediction
and quantifies uncertainty via tree‑level variance.
"""
import os
import joblib
import numpy as np
from backend.db.crud import get_unit_history

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'risk_regressor.pkl')
_reg_model = None
if os.path.exists(MODEL_PATH):
    _reg_model = joblib.load(MODEL_PATH)

def predict_risk_ml(db, unit_name: str, window: int = 5):
    """Single‑step prediction (kept for backward compatibility)."""
    if _reg_model is None:
        return None
    records = get_unit_history(db, unit_name, limit=window)
    if len(records) < window:
        return None
    seq = np.array([r.risk_score for r in reversed(records)])[::-1]
    return round(float(_reg_model.predict([seq])[0]), 2)

def predict_multi_step_confidence(db, unit_name: str, window: int = 5, steps: int = 6):
    """
    Iteratively predicts `steps` future risk scores using the RandomForest.
    Returns for each future step the mean, lower bound (mean - 2*std),
    and upper bound (mean + 2*std) obtained from individual tree predictions.
    """
    if _reg_model is None:
        return None

    records = get_unit_history(db, unit_name, limit=window)
    if len(records) < window:
        return None

    # Prepare initial sequence (oldest → newest)
    seq = np.array([r.risk_score for r in reversed(records)])[::-1].tolist()

    predictions = []
    for step in range(steps):
        # Collect predictions from all trees for the current window
        X = np.array([seq[-window:]])
        tree_preds = np.array([tree.predict(X)[0] for tree in _reg_model.estimators_])
        mean = np.mean(tree_preds)
        std = np.std(tree_preds)
        lower = mean - 2 * std
        upper = mean + 2 * std

        predictions.append({
            "step": step + 1,
            "mean": round(float(mean), 2),
            "lower": round(float(lower), 2),
            "upper": round(float(upper), 2)
        })

        # Append the mean to the sequence for the next iteration
        seq.append(mean)

    return predictions