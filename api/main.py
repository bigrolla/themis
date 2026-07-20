import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import LoanApplication, PredictionResponse
from src import cost as cost_mod
from src.data import FEATURE_COLS, normalize_categories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("themis.api")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_state = {"model": None, "metadata": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "xgboost_calibrated.joblib"
    if not model_path.exists():
        raise RuntimeError(
            f"Model artifact not found at {model_path}. Run `python -m src.train` first."
        )
    _state["model"] = joblib.load(model_path)

    metadata_path = MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            _state["metadata"] = json.load(f)
    else:
        _state["metadata"] = {"version": "unknown"}

    logger.info(
        "Model loaded: %s v%s (registry alias=%s)",
        _state["metadata"].get("registered_model_name", "n/a"),
        _state["metadata"].get("version", "n/a"),
        _state["metadata"].get("alias", "n/a"),
    )
    yield
    _state["model"] = None


app = FastAPI(
    title="Themis Credit Default API",
    description="Calibrated default-probability prediction with a cost-based accept/reject decision.",
    version="1.0.0",
    lifespan=lifespan,
)

# Public read-only demo endpoint, no auth/cookies/sensitive data -- open CORS
# is fine here and avoids hardcoding the portfolio site's domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["model"] is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    model = _state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()

    row = pd.DataFrame([application.model_dump()])[FEATURE_COLS]
    row = normalize_categories(row)

    probability = float(model.predict_proba(row)[:, 1][0])
    threshold = cost_mod.OPTIMAL_THRESHOLD_ANALYTIC
    decision = "reject" if probability >= threshold else "approve"

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "predict limit_bal=%.0f age=%d -> probability=%.4f decision=%s (%.1fms)",
        application.LIMIT_BAL, application.AGE, probability, decision, elapsed_ms,
    )

    return PredictionResponse(
        default_probability=probability,
        decision=decision,
        threshold_used=threshold,
        model_version=str(_state["metadata"].get("version", "unknown")),
    )
