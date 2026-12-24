"""FastAPI application."""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

from app.model import Classifier
from app.schemas import Health, Prediction, TumourFeatures

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, so a missing model fails fast instead of per request.
    app.state.classifier = Classifier(Path(os.getenv("MODEL_DIR", "models")))
    yield


app = FastAPI(title="ML Model Serving API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        "%s %s %s %.2fms", request.method, request.url.path, response.status_code, elapsed_ms
    )
    return response


@app.get("/health")
def health(request: Request) -> Health:
    return Health(status="ok", version=request.app.state.classifier.version)


@app.post("/predict")
def predict(features: TumourFeatures, request: Request) -> Prediction:
    classifier: Classifier = request.app.state.classifier
    label, probability = classifier.predict(features.model_dump())
    return Prediction(
        label=label, malignant_probability=round(probability, 4), version=classifier.version
    )
