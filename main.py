"""
Diabetes Prediction Backend — FastAPI
Run:  uvicorn main:app --reload --host 0.0.0.0 --port 8000
Docs: http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from model import train_model, predict
from schemas import PredictionInput, PredictionOutput


# ---------------------------------------------------------------------------
# Lifespan: train (or load) the model once when the server starts
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Train the KNN pipeline before the first request arrives."""
    app.state.model = train_model()          # returns the fitted Pipeline
    print("[startup] Model trained and ready.")
    yield
    # ── cleanup (nothing needed here) ──


# ---------------------------------------------------------------------------
# App & middleware
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Diabetes Prediction API",
    description="Predicts diabetes risk using a KNN classifier.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Simple liveness check."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
async def make_prediction(body: PredictionInput):
    """
    Accepts Age, BMI, Glucose, BloodPressure and returns
    whether the patient is diabetic or not.
    """
    result = predict(app.state.model, body)
    return result
