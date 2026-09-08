"""
FastAPI serving layer for the AI4I 2020 predictive maintenance model.

Loads the trained TensorFlow/Keras model (SMOTE-resampled, multiclass
failure-type classification) and the fitted scaler/feature/class metadata
produced by the notebook's "Save Model Artifacts" section, and exposes a
single /predict endpoint that returns the predicted failure type and the
full class probability distribution for a given set of sensor readings.

Model choice: TensorFlow NN trained on SMOTE-resampled data was selected
over Random Forest and PyTorch for the best macro recall and a ROC-AUC
essentially tied with PyTorch for the best of the three -- Random Forest's
higher raw accuracy is misleading here, since it comes with the worst
macro recall of the three (accuracy is dominated by the large "No Failure"
class). See the notebook's conclusion for the full reasoning, including
the target-leakage fix behind these numbers and the known RNF-class
limitation (Random Failure is not meaningfully detectable by any of the
three models -- this is a property of the dataset, not the model).
"""

from contextlib import asynccontextmanager
from enum import Enum

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tensorflow import keras

ARTIFACTS_DIR = "artifacts"

ml_models = {}


class MachineType(str, Enum):
    L = "L"
    M = "M"
    H = "H"


class SensorReading(BaseModel):
    type: MachineType = Field(..., description="Product quality variant: L, M, or H")
    air_temperature: float = Field(..., description="Air temperature in Kelvin")
    process_temperature: float = Field(..., description="Process temperature in Kelvin")
    rotational_speed: float = Field(..., description="Rotational speed in rpm")
    torque: float = Field(..., description="Torque in Nm")
    tool_wear: float = Field(..., description="Tool wear in minutes")

    model_config = {
        "json_schema_extra": {
            "example": {
                "type": "M",
                "air_temperature": 298.1,
                "process_temperature": 308.6,
                "rotational_speed": 1551,
                "torque": 42.8,
                "tool_wear": 0,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_failure_type: str
    confidence: float
    class_probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifacts once at startup, not per-request
    ml_models["model"] = keras.models.load_model(
        f"{ARTIFACTS_DIR}/predictive_maintenance_model.keras"
    )

    metadata = joblib.load(f"{ARTIFACTS_DIR}/pipeline_metadata.joblib")
    ml_models["scaler"] = metadata["scaler"]
    ml_models["feature_columns"] = metadata["features"]
    ml_models["class_names"] = metadata["class_names"]

    yield
    ml_models.clear()


app = FastAPI(
    title="Predictive Maintenance API",
    description="Predicts the specific machine failure type from industrial sensor "
    "readings, using a TensorFlow/Keras model trained on SMOTE-resampled AI4I 2020 data.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": "model" in ml_models}


@app.post("/predict", response_model=PredictionResponse)
def predict(reading: SensorReading):
    feature_columns = ml_models["feature_columns"]
    scaler = ml_models["scaler"]
    model = ml_models["model"]
    class_names = ml_models["class_names"]

    # Build a single-row DataFrame matching the training-time feature shape
    raw = pd.DataFrame([{
        "type": reading.type.value,
        "air_temperature": reading.air_temperature,
        "process_temperature": reading.process_temperature,
        "rotational_speed": reading.rotational_speed,
        "torque": reading.torque,
        "tool_wear": reading.tool_wear,
    }])

    # Engineered features -- must match the notebook's feature engineering
    # section exactly, since the model was trained on these derived columns.
    raw["power"] = raw["rotational_speed"] * raw["torque"]
    raw["temperature_difference"] = raw["process_temperature"] - raw["air_temperature"]

    encoded = pd.get_dummies(raw, columns=["type"])

    # Ensure every column the model was trained on is present, in the same order
    for col in feature_columns:
        if col not in encoded.columns:
            encoded[col] = 0
    encoded = encoded[feature_columns]

    scaled = scaler.transform(encoded)

    probabilities = model.predict(scaled, verbose=0)[0]
    predicted_idx = int(np.argmax(probabilities))

    return PredictionResponse(
        predicted_failure_type=class_names[predicted_idx],
        confidence=round(float(probabilities[predicted_idx]), 4),
        class_probabilities={
            name: round(float(prob), 4) for name, prob in zip(class_names, probabilities)
        },
    )
