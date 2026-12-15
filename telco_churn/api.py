"""FastAPI service for the frozen TP06 churn Pipeline.

At startup the process reads two local files written by
``telco_churn.scripts.export_serving_model``: ``model_info.json`` and the Pipeline it
names. It never fits a model, never contacts MLflow and never resolves a registry alias.

Run it with::

    uv run --locked uvicorn telco_churn.api:app --host 127.0.0.1 --port 8000

Set ``TELCO_SERVING_DIR`` to serve a bundle stored somewhere other than
``<project>/artifacts/serving``.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from telco_churn.scripts.train_pipeline import FEATURES, parse_features

SERVING_DIR_ENV = "TELCO_SERVING_DIR"
DEFAULT_SERVING_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "serving"
MODEL_INFO_FILE = "model_info.json"
EXPORT_COMMAND = "uv run python -m telco_churn.scripts.export_serving_model"

# Uvicorn configures handlers for this logger, so our startup messages appear in its output.
logger = logging.getLogger("uvicorn.error")


class ModelLoadError(RuntimeError):
    """The serving bundle is missing, unreadable or inconsistent with its manifest."""


@dataclass(frozen=True)
class ServingModel:
    """Everything a request needs, loaded once at startup."""

    pipeline: Any
    version: str
    positive_index: int


def resolve_serving_dir() -> Path:
    """Return the bundle directory, independent of the current working directory."""
    configured = os.environ.get(SERVING_DIR_ENV)
    return Path(configured).resolve() if configured else DEFAULT_SERVING_DIR


def load_serving_model(serving_dir: Path) -> ServingModel:
    """Load and check the exported Pipeline and its manifest. Only load trusted bundles."""
    info_path = serving_dir / MODEL_INFO_FILE
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        artifact_path = serving_dir / info["artifact"]
        artifact_bytes = artifact_path.read_bytes()
        expected_sha256 = info["artifact_sha256"]
        version = str(info["registered_model_version"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # str() keeps the missing path that repr() drops; the type name labels a bare KeyError.
        reason = f"{type(exc).__name__}: {exc}"
        raise ModelLoadError(f"cannot read serving bundle in {serving_dir}: {reason}") from exc

    # Hash the exact bytes we unpickle, so the checked file is the loaded file.
    actual_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ModelLoadError(
            f"{artifact_path} has sha256 {actual_sha256}, but {info_path} expects "
            f"{expected_sha256}"
        )
    try:
        pipeline = joblib.load(io.BytesIO(artifact_bytes))
        classes = pipeline.classes_.tolist()
    except Exception as exc:
        raise ModelLoadError(f"cannot load Pipeline from {artifact_path}: {exc!r}") from exc

    if 1 not in classes or classes != info.get("classes"):
        raise ModelLoadError(f"Pipeline classes {classes} do not match {info_path}")
    if info.get("input_columns") != FEATURES:
        raise ModelLoadError(f"{info_path} input_columns differ from the TP02 features")
    return ServingModel(pipeline=pipeline, version=version, positive_index=classes.index(1))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the serving bundle once; refuse to start without it."""
    serving_dir = resolve_serving_dir()
    try:
        app.state.model = load_serving_model(serving_dir)
    except ModelLoadError as exc:
        logger.error(
            "Cannot start the churn API: %s. Rebuild the bundle with `%s`, or set %s to a "
            "directory containing %s and its Pipeline.",
            exc,
            EXPORT_COMMAND,
            SERVING_DIR_ENV,
            MODEL_INFO_FILE,
        )
        raise
    logger.info("Loaded churn model version %s from %s", app.state.model.version, serving_dir)
    yield


NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Customer(BaseModel):
    """One customer described by the six raw TP02 inputs."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [
                {
                    "tenure": 12,
                    "MonthlyCharges": 69.9,
                    "TotalCharges": 820.0,
                    "Contract": "Month-to-month",
                    "InternetService": "Fiber optic",
                    "PaymentMethod": "Electronic check",
                }
            ]
        },
    )

    tenure: int = Field(ge=0, description="Months as a customer.")
    MonthlyCharges: NonNegativeFloat
    TotalCharges: NonNegativeFloat | None = Field(
        description="Required. null is allowed and is imputed with the training median."
    )
    Contract: str
    InternetService: str
    PaymentMethod: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1, description="Probability of class 1.")
    model_version: str


app = FastAPI(title="Telco churn API", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_version=request.app.state.model.version)


@app.post("/predict")
def predict(customer: Customer, request: Request) -> PredictionResponse:
    model: ServingModel = request.app.state.model
    row = parse_features(pd.DataFrame([customer.model_dump()], columns=FEATURES))
    probability = model.pipeline.predict_proba(row)[0, model.positive_index]
    return PredictionResponse(churn_probability=float(probability), model_version=model.version)
