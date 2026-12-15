"""TP06 API tests against a serving bundle built from the synthetic fixtures.

They need no MLflow server and no file under artifacts/, so they run in CI.
"""

import json

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from telco_churn.api import MODEL_INFO_FILE, SERVING_DIR_ENV, ModelLoadError, app
from telco_churn.scripts.train_pipeline import FEATURES, parse_features

CUSTOMER = {
    "tenure": 12,
    "MonthlyCharges": 69.9,
    "TotalCharges": 820.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
}


def expected_probability(pipeline, customer):
    """Score one customer the way TP02 does, outside the API."""
    row = parse_features(pd.DataFrame([customer], columns=FEATURES))
    return pipeline.predict_proba(row)[0, list(pipeline.classes_).index(1)]


def test_health_reports_loaded_model_version(client):
    """The health check answers 200 with the version read from the manifest."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "test"}


def test_predict_matches_pipeline_probability(client, fitted_pipeline):
    """The API returns the same class-1 probability as calling the Pipeline directly."""
    response = client.post("/predict", json=CUSTOMER)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"churn_probability", "model_version"}
    assert isinstance(body["churn_probability"], float)
    assert body["model_version"] == "test"
    np.testing.assert_allclose(
        body["churn_probability"], expected_probability(fitted_pipeline, CUSTOMER), atol=1e-6
    )


def test_null_total_charges_is_imputed_like_training(client, fitted_pipeline):
    """An explicit null TotalCharges reaches the Pipeline's median imputer."""
    customer = {**CUSTOMER, "TotalCharges": None}

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    np.testing.assert_allclose(
        response.json()["churn_probability"],
        expected_probability(fitted_pipeline, customer),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({k: v for k, v in CUSTOMER.items() if k != "Contract"}, id="missing-field"),
        pytest.param(
            {k: v for k, v in CUSTOMER.items() if k != "TotalCharges"}, id="omitted-null-field"
        ),
        pytest.param({**CUSTOMER, "customerID": "0001-ABCD"}, id="customer-id"),
        pytest.param({**CUSTOMER, "Churn": "Yes"}, id="label"),
        pytest.param({**CUSTOMER, "tenure": -1}, id="negative-tenure"),
        pytest.param({**CUSTOMER, "tenure": "12"}, id="string-tenure"),
        pytest.param({**CUSTOMER, "tenure": 1.5}, id="fractional-tenure"),
        pytest.param({**CUSTOMER, "MonthlyCharges": -0.01}, id="negative-charges"),
        pytest.param({**CUSTOMER, "TotalCharges": " "}, id="blank-total-charges"),
        pytest.param({**CUSTOMER, "Contract": None}, id="null-category"),
    ],
)
def test_invalid_customer_is_rejected(client, payload):
    """The schema refuses anything that is not one well-formed customer."""
    assert client.post("/predict", json=payload).status_code == 422


def test_startup_fails_without_artifact(serving_dir, monkeypatch):
    """A missing Pipeline file stops startup instead of serving without a model."""
    (serving_dir / "pipeline.joblib").unlink()
    monkeypatch.setenv(SERVING_DIR_ENV, str(serving_dir))

    with pytest.raises(ModelLoadError, match="cannot read serving bundle"), TestClient(app):
        pass


def test_startup_fails_on_checksum_mismatch(serving_dir, monkeypatch):
    """An artifact that differs from the manifest's sha256 is never unpickled."""
    info_path = serving_dir / MODEL_INFO_FILE
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["artifact_sha256"] = "0" * 64
    info_path.write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setenv(SERVING_DIR_ENV, str(serving_dir))

    with pytest.raises(ModelLoadError, match="sha256"), TestClient(app):
        pass
