"""
FastAPI serving layer for the AI4I 2020 predictive maintenance model.

Loads the trained PyTorch model (SMOTE-resampled training strategy),
fitted scaler, feature column order, and deployment config produced by
the notebook's "Save Model Artifacts" section, and exposes a single
/predict endpoint that returns a failure probability and classification
for a given set of sensor readings.

Model choice: PyTorch NN trained on SMOTE-resampled data was selected
over class-weighted Keras for its higher, more stable ROC-AUC across
repeated training runs -- see the notebook's conclusion for the full
reasoning and the precision-recall analysis behind the 0.6 threshold.
"""

from contextlib import asynccontextmanager
from enum import Enum
import json

import joblib
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel, Field

ARTIFACTS_DIR = "artifacts"

ml_models = {}


class FailureClassifier(nn.Module):
    """Must match the architecture trained in the notebook exactly --
    only the weights are saved, not the architecture definition."""

    def __init__(self, input_dim):
        super(FailureClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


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
    failure_probability: float
    failure_predicted: bool
    threshold_used: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifacts once at startup, not per-request
    checkpoint = torch.load(f"{ARTIFACTS_DIR}/model.pt", map_location="cpu")
    model = FailureClassifier(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    ml_models["model"] = model

    ml_models["scaler"] = joblib.load(f"{ARTIFACTS_DIR}/scaler.joblib")

    with open(f"{ARTIFACTS_DIR}/feature_columns.json") as f:
        ml_models["feature_columns"] = json.load(f)

    with open(f"{ARTIFACTS_DIR}/deployment_config.json") as f:
        ml_models["deployment_config"] = json.load(f)

    yield
    ml_models.clear()


app = FastAPI(
    title="Predictive Maintenance API",
    description="Predicts machine failure probability from industrial sensor readings, "
    "using a PyTorch model trained on SMOTE-resampled AI4I 2020 data.",
    version="1.0.0",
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
    threshold = ml_models["deployment_config"]["decision_threshold"]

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

    with torch.no_grad():
        input_tensor = torch.tensor(scaled, dtype=torch.float32)
        probability = float(model(input_tensor).item())

    return PredictionResponse(
        failure_probability=round(probability, 4),
        failure_predicted=probability >= threshold,
        threshold_used=threshold,
    )
