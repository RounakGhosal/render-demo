"""
Model training & prediction logic.

-  train_model()  →  fits the StandardScaler + KNN pipeline and returns it.
-  predict(model, input_schema)  →  runs inference and returns a dict the
                                     /predict endpoint can serialise.

Swap the hard-coded `DATA` dict for a CSV / DB call when you're ready to
scale up.
"""

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from schemas import PredictionInput


# ---------------------------------------------------------------------------
# Training data  (replace with pd.read_csv("data.csv") in production)
# ---------------------------------------------------------------------------
DATA = {
    "Age":            [25, 30, 35, 40, 45, 28, 50, 33, 60, 38],
    "BMI":            [22.5, 27.8, 30.2, 32.0, 29.5, 24.0, 34.5, 26.1, 36.0, 28.0],
    "Glucose":        [85, 90, 110, 130, 120, 88, 140, 95, 150, 105],
    "BloodPressure":  [72, 75, 78, 80, 82, 70, 85, 76, 88, 79],
    "Outcome":        [0,  0,  1,  1,  1,  0,  1,  0,  1,  0],
}

FEATURE_COLS = ["Age", "BMI", "Glucose", "BloodPressure"]


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train_model() -> Pipeline:
    """Build & fit the KNN pipeline. Returns the fitted Pipeline object."""
    df = pd.DataFrame(DATA)
    X = df[FEATURE_COLS]
    y = df["Outcome"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="distance",
        )),
    ])

    pipeline.fit(X, y)
    return pipeline


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def predict(model: Pipeline, data: PredictionInput) -> dict:
    """
    Run a single prediction.

    Parameters
    ----------
    model : fitted sklearn Pipeline
    data  : validated Pydantic input

    Returns
    -------
    dict  compatible with PredictionOutput schema
    """
    # Build a single-row DataFrame with the exact column names the
    # pipeline was trained on — order matters for StandardScaler.
    input_df = pd.DataFrame([{
        "Age":            data.age,
        "BMI":            data.bmi,
        "Glucose":        data.glucose,
        "BloodPressure":  data.blood_pressure,
    }])

    prediction = model.predict(input_df)[0]  # 0 or 1

    return {
        "diabetic":       bool(prediction),
        "label":          "Diabetic" if prediction == 1 else "Not Diabetic",
        "input_received": data,
    }
