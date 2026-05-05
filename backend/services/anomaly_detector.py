"""
Anomaly detection using a pre‑trained IsolationForest model.
Marks each data point as normal (1) or anomaly (-1).
"""
import os
import joblib
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'anomaly_model.pkl')
_anomaly_model = None
if os.path.exists(MODEL_PATH):
    _anomaly_model = joblib.load(MODEL_PATH)

def detect_anomalies(scores: list):
    """
    Accepts a list of risk scores (float) and returns a list of labels:
     1 for normal, -1 for anomaly.
    """
    if _anomaly_model is None or len(scores) == 0:
        return [1] * len(scores)
    X = np.array(scores).reshape(-1, 1)
    return _anomaly_model.predict(X).tolist()