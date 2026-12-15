"""Small, synthetic fixtures for the TP04 behavior tests and the TP06 API tests."""

import hashlib
import json

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.api import MODEL_INFO_FILE, SERVING_DIR_ENV, app
from telco_churn.scripts.train_pipeline import FEATURES, build_pipeline, parse_features


@pytest.fixture
def sample_features():
    """Return sixteen invented customers using the six documented model inputs."""
    return pd.DataFrame(
        {
            "tenure": [1, 2, 4, 6, 9, 12, 15, 18, 24, 30, 36, 42, 48, 55, 63, 72],
            "MonthlyCharges": [
                20.0,
                25.5,
                32.0,
                38.0,
                45.0,
                51.0,
                58.0,
                63.0,
                68.0,
                74.0,
                79.0,
                83.0,
                88.0,
                93.0,
                99.0,
                105.0,
            ],
            "TotalCharges": [
                20.0,
                51.0,
                128.0,
                228.0,
                405.0,
                612.0,
                870.0,
                1134.0,
                1632.0,
                2220.0,
                2844.0,
                3486.0,
                4224.0,
                5115.0,
                6237.0,
                7560.0,
            ],
            "Contract": [
                "Month-to-month",
                "Month-to-month",
                "One year",
                "One year",
                "Two year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
                "Two year",
            ],
            "InternetService": [
                "DSL",
                "Fiber optic",
                "DSL",
                "No",
                "Fiber optic",
                "DSL",
                "No",
                "Fiber optic",
                "DSL",
                "No",
                "Fiber optic",
                "DSL",
                "No",
                "Fiber optic",
                "DSL",
                "No",
            ],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        }
    )


@pytest.fixture
def sample_target():
    """Return both churn classes, independent from the feature fixture."""
    return pd.Series([1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], name="Churn")


@pytest.fixture
def fitted_pipeline(sample_features, sample_target):
    """Fit the production pipeline builder on synthetic training data only."""
    pipeline = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    pipeline.fit(parse_features(sample_features), sample_target)
    return pipeline


@pytest.fixture
def serving_dir(tmp_path, fitted_pipeline):
    """Write a bundle shaped like the TP06 export: a Pipeline plus its manifest."""
    artifact = tmp_path / "pipeline.joblib"
    joblib.dump(fitted_pipeline, artifact)
    info = {
        "registered_model_name": "telco-churn",
        "registered_model_version": "test",
        "artifact": artifact.name,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "input_columns": FEATURES,
        "classes": [0, 1],
        "positive_class_index": 1,
    }
    (tmp_path / MODEL_INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


@pytest.fixture
def client(serving_dir, monkeypatch):
    """Start the app, running its lifespan, against the temporary bundle."""
    monkeypatch.setenv(SERVING_DIR_ENV, str(serving_dir))
    with TestClient(app) as test_client:
        yield test_client
