"""TP06 part 3: the contract checker accepts the right model and rejects a plausible wrong one.

Everything runs in process against a temporary bundle: no MLflow, no artifacts/ directory.
"""

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from urllib.error import URLError

from fastapi.testclient import TestClient
import joblib
import pytest
from sklearn.base import clone

from telco_churn.api import MODEL_INFO_FILE, SERVING_DIR_ENV, app
from telco_churn.scripts.check_api_contract import call, direct_reference, report, run_checks
from telco_churn.scripts.train_pipeline import parse_features

BASE = "http://testserver"
TOLERANCE = 1e-6
CUSTOMER = {
    "tenure": 12,
    "MonthlyCharges": 69.9,
    "TotalCharges": 820.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
}


def through(client):
    """Adapt a TestClient to the checker's send(method, url, payload) interface."""

    def send(method, url, payload):
        response = client.request(method, url, json=payload)
        return response.status_code, response.json()

    return send


@pytest.fixture
def example(serving_dir):
    path = serving_dir / "customer.json"
    path.write_text(json.dumps(CUSTOMER), encoding="utf-8")
    return path


def test_all_checks_pass_against_the_bundle_being_served(client, serving_dir):
    info, reference = direct_reference(serving_dir, CUSTOMER)

    checks = run_checks(
        BASE, info["registered_model_version"], reference, CUSTOMER, TOLERANCE, through(client)
    )

    assert [name for name, _, _ in checks] == [
        "health",
        "predict",
        "reference",
        "missing Contract",
    ]
    assert all(passed for _, passed, _ in checks), checks


def test_wrong_model_under_the_right_version_fails_only_the_reference(
    serving_dir, fitted_pipeline, sample_features, sample_target, monkeypatch
):
    info, reference = direct_reference(serving_dir, CUSTOMER)
    # Flipped labels give roughly 1 - p, which is only distinguishable when p is not 0.5.
    assert abs(reference - 0.5) > 0.01

    wrong = clone(fitted_pipeline).fit(parse_features(sample_features), 1 - sample_target)
    artifact = serving_dir / info["artifact"]
    joblib.dump(wrong, artifact)
    info["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (serving_dir / MODEL_INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setenv(SERVING_DIR_ENV, str(serving_dir))

    with TestClient(app) as wrong_client:
        checks = run_checks(BASE, "test", reference, CUSTOMER, TOLERANCE, through(wrong_client))

    # Healthy, HTTP 200, valid probability, right version, right 422: still the wrong model.
    assert [passed for _, passed, _ in checks] == [True, True, False, True]


def test_a_server_that_always_answers_200_is_rejected(serving_dir, example, capsys):
    def always_ok(method, url, payload):
        return 200, {"status": "ok", "churn_probability": 0.5, "model_version": "test"}

    _, reference = direct_reference(serving_dir, CUSTOMER)
    assert abs(reference - 0.5) > TOLERANCE

    checks = run_checks(BASE, "test", reference, CUSTOMER, TOLERANCE, always_ok)

    assert [passed for _, passed, _ in checks] == [True, True, False, False]
    assert report(BASE, serving_dir, example, TOLERANCE, send=always_ok) == 1
    assert "2/4 checks passed" in capsys.readouterr().out


def test_report_exits_0_through_the_real_app(client, serving_dir, example, capsys):
    assert report(BASE, serving_dir, example, TOLERANCE, send=through(client)) == 0

    out = capsys.readouterr().out
    assert "4/4 checks passed" in out
    assert "FAIL" not in out


def test_report_exits_2_when_the_api_is_unreachable(serving_dir, example, capsys):
    def refused(method, url, payload):
        raise URLError(ConnectionRefusedError("connection refused"))

    assert report(BASE, serving_dir, example, TOLERANCE, send=refused) == 2
    assert "cannot reach" in capsys.readouterr().err


def test_report_exits_2_before_calling_the_api_when_the_checksum_differs(
    serving_dir, example, capsys
):
    info_path = serving_dir / MODEL_INFO_FILE
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["artifact_sha256"] = "0" * 64
    info_path.write_text(json.dumps(info), encoding="utf-8")

    def must_not_be_called(method, url, payload):
        raise AssertionError("the API was called without a trusted reference")

    assert report(BASE, serving_dir, example, TOLERANCE, send=must_not_be_called) == 2
    assert "sha256" in capsys.readouterr().err


class _ValidationError(BaseHTTPRequestHandler):
    """Answer every POST with the 422 body FastAPI sends for a missing field."""

    body = b'{"detail":[{"type":"missing","loc":["body","Contract"],"msg":"Field required"}]}'

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(422)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


def test_call_returns_the_body_of_an_error_response():
    """urllib raises on 4xx; call() must still hand back the status and the JSON body."""
    server = HTTPServer(("127.0.0.1", 0), _ValidationError)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/predict"
        status, body = call("POST", url, {"tenure": 12})
    finally:
        server.shutdown()
        server.server_close()

    assert status == 422
    assert body["detail"][0]["loc"] == ["body", "Contract"]
