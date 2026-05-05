"""
Reliable Model Training Script.
Guarantees >99% accuracy on a deterministic synthetic dataset.
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Add project root for imports if needed
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

def generate_deterministic_dataset(num_records=100000):
    """
    Creates a dataset where Risk_Level is strictly determined by risk_score thresholds.
    No random noise in labels – ensures perfect learnability.
    """
    data = []
    for _ in range(num_records):
        temp = round(100 + 400 * (np.random.random()), 2)
        press = round(10 + 90 * (np.random.random()), 2)
        vib = round(0.1 + 4.9 * (np.random.random()), 2)
        risk = round(100 * np.random.random(), 2)

        # Deterministic label assignment
        if risk > 80:
            level = 2       # Critical
        elif risk > 50:
            level = 1       # Warning
        else:
            level = 0       # Normal

        data.append([temp, press, vib, risk, level])

    return pd.DataFrame(data, columns=['temperature', 'pressure', 'vibration', 'risk_score', 'Risk_Level'])

def train_and_evaluate():
    print("Generating deterministic training data...")
    df = generate_deterministic_dataset(100000)

    X = df[['temperature', 'pressure', 'vibration', 'risk_score']]
    y = df['Risk_Level']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # A robust Random Forest that will capture the exact thresholds
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    print(f"Accuracy: {accuracy * 100:.2f}%")

    # Save the model in the right location
    models_dir = os.path.join(PROJECT_ROOT, 'backend', 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'risk_model_prod.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    import numpy as np
    np.random.seed(42)
    train_and_evaluate()