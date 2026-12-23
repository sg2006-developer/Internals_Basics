"""FastAPI model-serving service.

Run:  uvicorn src.api:app --host 0.0.0.0 --port 8888
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.predictor import ModelNotFoundError, Predictor

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

_R = config.FEATURE_RANGES


class Features(BaseModel):
    """Input features; ranges come from the problem statement (422 if outside)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "slope_degrees": 31.9,
                "rainfall_mm": 315.3,
                "soil_depth_m": 2.4,
                "vegetation_index": 0.6,
            }
        },
    )

    slope_degrees: float = Field(..., ge=_R["slope_degrees"][0], le=_R["slope_degrees"][1])
    rainfall_mm: float = Field(..., ge=_R["rainfall_mm"][0], le=_R["rainfall_mm"][1])
    soil_depth_m: float = Field(..., ge=_R["soil_depth_m"][0], le=_R["soil_depth_m"][1])
    vegetation_index: float = Field(..., ge=_R["vegetation_index"][0], le=_R["vegetation_index"][1])


class BatchRequest(BaseModel):
    instances: list[Features] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    prediction: float


class BatchPrediction(BaseModel):
    predictions: list[float]
    model_name: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not per request. A missing model leaves the
    # service up but unhealthy so orchestrators can see why.
    try:
        app.state.predictor = Predictor()
        log.info("loaded model %s", app.state.predictor.name)
    except ModelNotFoundError as exc:
        app.state.predictor = None
        log.error("%s", exc)
    yield


app = FastAPI(
    title="GeoSurvey Land Stability API",
    version="1.0.0",
    description="Predicts land_stability_score from slope, rainfall, soil depth and vegetation.",
    lifespan=lifespan,
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = request_id
    log.info(
        "%s %s %s %.1fms id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


def _predictor(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return predictor


@app.get("/health")
def health(request: Request):
    loaded = request.app.state.predictor is not None
    # Exact body required by the CIE brief when healthy.
    return {"status": "healthy" if loaded else "unhealthy", "model_loaded": loaded}


@app.get("/model")
def model_info(request: Request):
    return _predictor(request).metadata


@app.post("/infer", response_model=Prediction)
def infer(data: Features, request: Request):
    prediction = _predictor(request).predict_one(data.model_dump())
    if config.RECORD_RESULTS:
        _record_step3(data, prediction)
    return {"prediction": prediction}


@app.post("/infer/batch", response_model=BatchPrediction)
def infer_batch(batch: BatchRequest, request: Request):
    predictor = _predictor(request)
    preds = predictor.predict([row.model_dump() for row in batch.instances])
    return {"predictions": preds, "model_name": predictor.name}


def _record_step3(data: Features, prediction: float) -> None:
    """Write the CIE Task 3 proof file (opt-in via RECORD_RESULTS=1)."""
    result = {
        "health_endpoint": "/health",
        "predict_endpoint": "/infer",
        "port": config.API_PORT,
        "health_response": {"status": "healthy", "model_loaded": True},
        "test_input": data.model_dump(),
        "prediction": prediction,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "step3_s4.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
