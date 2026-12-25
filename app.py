import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("PROSKI_MODEL_PATH", "rf_smote_expanded.pkl")

STAGE_SCORE_MAP = {
    "Not a Fit": 0,
    "Screening Round": 30,
    "First Round Technical": 40,
    "On Hold": 60,
    "Second Round Technical": 70,
    "HR round": 80,
    "Selected for the Job": 100,
}

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        ml_models["rf"] = pickle.load(f)
    yield
    ml_models.clear()


app = FastAPI(title="ProSki Hiring Stage Predictor", lifespan=lifespan)


class ProSkiInput(BaseModel):
    generic_proski: float = Field(..., ge=0.0, le=1.0)
    candidate_proski: float = Field(..., ge=0.0, le=1.0)
    job_proski: float = Field(..., ge=0.0, le=1.0)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "rf" in ml_models,
        "features": ["generic_proski", "candidate_proski", "job_proski"],
    }


@app.post("/predict")
def predict(payload: ProSkiInput):
    model = ml_models.get("rf")
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    X = np.array(
        [[payload.generic_proski, payload.candidate_proski, payload.job_proski]],
        dtype=float,
    )
    predicted_stage = str(model.predict(X)[0])
    probs = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(model.classes_, model.predict_proba(X)[0])
    }
    return {
        "predicted_stage": predicted_stage,
        "mapped_score": STAGE_SCORE_MAP.get(predicted_stage),
        "class_probabilities": probs,
    }
