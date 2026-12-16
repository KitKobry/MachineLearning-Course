from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .config import LOG_PATH, MODEL_PATH
from .inference import OnnxPredictor, image_sha256


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: list[list[float]]


def append_request_log(record: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"ONNX model not found at {MODEL_PATH}. Run this app from the repository root "
            "and make sure Lab 8 has been completed."
        )
    app.state.predictor = OnnxPredictor(MODEL_PATH)
    yield
    app.state.predictor = None


app = FastAPI(
    title="Fashion-MNIST Inference API",
    version="1.0.0",
    description="Lab 10 deployment prototype using a pre-exported ONNX model.",
    lifespan=lifespan,
)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/health")
def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    return {
        "status": "ok" if predictor is not None else "unavailable",
        "model_loaded": predictor is not None,
        "model": MODEL_PATH.name,
    }


@app.post("/predict")
def predict(payload: PredictRequest, request: Request):
    started = time.perf_counter()
    image_hash = image_sha256(payload.image)
    try:
        probabilities, prediction, confidence = request.app.state.predictor.predict(
            payload.image
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        append_request_log({
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": image_hash,
            "input_mean": float(__import__("numpy").mean(payload.image)),
            "input_std": float(__import__("numpy").std(payload.image)),
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "status": "ok",
        })
        return {
            "prediction": prediction,
            "probabilities": [float(x) for x in probabilities],
            "confidence": confidence,
            "latency_ms": latency_ms,
        }
    except ValueError as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        append_request_log({
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": image_hash,
            "input_mean": float(__import__("numpy").mean(payload.image)),
            "input_std": float(__import__("numpy").std(payload.image)),
            "prediction": None,
            "confidence": None,
            "latency_ms": latency_ms,
            "status": "rejected",
            "error": str(exc),
        })
        return JSONResponse(status_code=400, content={"detail": str(exc)})
