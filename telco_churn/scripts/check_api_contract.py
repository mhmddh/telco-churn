"""Check a running churn API against the exported Pipeline it is supposed to serve.

The reference probability comes straight from the serving bundle: the Pipeline file is
hashed against ``model_info.json`` and then scored with TP02 ``predict_batch``, outside the
API. The API is called over plain HTTP, so the same command checks the local process on
port 8000 and the container on port 8001. Nothing here contacts MLflow.

Checks, all on the same ``examples/customer.json`` record:

1. ``GET /health`` answers 200 with the manifest's model version.
2. ``POST /predict`` answers 200 with a finite probability in [0, 1] and the same version.
3. That probability is within ``--tolerance`` (default 1e-6, absolute) of the reference.
4. The same record without ``Contract`` is refused with 422 naming the missing field.

A 200 alone does not prove the right model is packaged: a stale or retrained artifact,
swapped class columns or different preprocessing still return a plausible probability.
Check 3 is the one that ties the answer to this bundle.

Usage::

    uv run --locked python -m telco_churn.scripts.check_api_contract --url http://127.0.0.1:8000

Exit status: 0 when every check passes, 1 when any check fails, 2 when the bundle or the
example cannot be read or the API cannot be reached.
"""

import argparse
from collections.abc import Callable
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from telco_churn.api import MODEL_INFO_FILE, resolve_serving_dir
from telco_churn.scripts.predict_pipeline import predict_batch
from telco_churn.scripts.train_pipeline import PROJECT_ROOT

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_EXAMPLE = PROJECT_ROOT / "examples" / "customer.json"
DEFAULT_TOLERANCE = 1e-6

Check = tuple[str, bool, str]
Send = Callable[[str, str, dict[str, Any] | None], tuple[int, Any]]


def direct_reference(serving_dir: Path, customer: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Return the manifest and the class-1 probability computed without the API."""
    info = json.loads((serving_dir / MODEL_INFO_FILE).read_text(encoding="utf-8"))
    artifact_bytes = (serving_dir / info["artifact"]).read_bytes()
    actual_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    if actual_sha256 != info["artifact_sha256"]:
        raise ValueError(
            f"{info['artifact']} has sha256 {actual_sha256}, but the manifest expects "
            f"{info['artifact_sha256']}"
        )
    # Unpickle the bytes just hashed. Only load bundles from a trusted source.
    scores = predict_batch(io.BytesIO(artifact_bytes), pd.DataFrame([customer]))
    return info, float(scores["score"].iloc[0])


def call(
    method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 10.0
) -> tuple[int, Any]:
    """Send one request and return the status and the JSON body (or its text)."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if payload is None else {"Content-Type": "application/json"}
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except HTTPError as exc:  # 4xx and 5xx still carry the body we want to inspect.
        with exc:
            status, raw = exc.code, exc.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


def compact(body: Any, limit: int = 160) -> str:
    """Render a response body on one ASCII line."""
    text = body if isinstance(body, str) else json.dumps(body, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def describe_errors(errors: Any) -> str:
    """Summarize FastAPI validation errors as 'type loc: msg', leaving out the echoed input."""
    if not isinstance(errors, list):
        return compact(errors)
    parts = []
    for error in errors:
        if isinstance(error, dict):
            location = ".".join(str(part) for part in error.get("loc", []))
            parts.append(f"{error.get('type')} {location}: {error.get('msg')}")
    return "; ".join(parts) or compact(errors)


def run_checks(
    base_url: str,
    version: str,
    reference: float,
    customer: dict[str, Any],
    tolerance: float,
    send: Send = call,
) -> list[Check]:
    """Run the four contract checks and return (name, passed, detail) for each."""
    base = base_url.rstrip("/")
    checks: list[Check] = []

    status, body = send("GET", f"{base}/health", None)
    healthy = (
        status == 200
        and isinstance(body, dict)
        and body.get("status") == "ok"
        and body.get("model_version") == version
    )
    checks.append(("health", healthy, f"HTTP {status} {compact(body)}"))

    status, body = send("POST", f"{base}/predict", customer)
    probability = body.get("churn_probability") if isinstance(body, dict) else None
    is_number = isinstance(probability, int | float) and not isinstance(probability, bool)
    valid = (
        status == 200
        and is_number
        and math.isfinite(probability)
        and 0.0 <= probability <= 1.0
        and body.get("model_version") == version
    )
    checks.append(("predict", valid, f"HTTP {status} {compact(body)}"))

    if is_number:
        difference = abs(probability - reference)
        checks.append(
            (
                "reference",
                difference <= tolerance,
                f"|api - reference| = {difference:.3g}, tolerance {tolerance:g}",
            )
        )
    else:
        checks.append(("reference", False, "no probability to compare"))

    incomplete = {name: value for name, value in customer.items() if name != "Contract"}
    status, body = send("POST", f"{base}/predict", incomplete)
    errors = body.get("detail") if isinstance(body, dict) else body
    names_contract = isinstance(errors, list) and any(
        isinstance(error, dict)
        and error.get("type") == "missing"
        and error.get("loc") == ["body", "Contract"]
        for error in errors
    )
    detail = f"HTTP {status} {describe_errors(errors)}"
    checks.append(("missing Contract", status == 422 and names_contract, detail))
    return checks


def report(
    base_url: str, serving_dir: Path, example: Path, tolerance: float, send: Send = call
) -> int:
    """Print the provenance and every check; return the process exit status."""
    try:
        customer = json.loads(example.read_text(encoding="utf-8"))
        if not isinstance(customer, dict):
            raise TypeError(f"{example} must hold one JSON object")
        info, reference = direct_reference(serving_dir, customer)
        version = str(info["registered_model_version"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"cannot build the reference: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"API        {base_url}")
    print(
        f"bundle     {serving_dir} ({info.get('registered_model_name', '?')} "
        f"version {version}, sha256 {info['artifact_sha256'][:12]}...)"
    )
    print(f"example    {example}")
    exported = info.get("reference_probability")
    note = f", manifest recorded {exported!r}" if exported is not None else ""
    print(f"reference  {reference!r} (Pipeline scored directly{note})")

    try:
        checks = run_checks(base_url, version, reference, customer, tolerance, send)
    except OSError as exc:  # URLError, refused connections and timeouts.
        print(f"cannot reach {base_url}: {getattr(exc, 'reason', exc)}", file=sys.stderr)
        return 2

    width = max(len(name) for name, _, _ in checks)
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {detail}")
    failed = sum(not passed for _, passed, _ in checks)
    print(f"{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API base URL (default {DEFAULT_URL})")
    parser.add_argument(
        "--serving-dir",
        type=Path,
        default=resolve_serving_dir(),
        help="bundle holding model_info.json and the Pipeline",
    )
    parser.add_argument("--example", type=Path, default=DEFAULT_EXAMPLE, help="one customer")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="largest accepted absolute difference from the reference",
    )
    args = parser.parse_args()
    if urlsplit(args.url).scheme not in {"http", "https"}:
        parser.error("--url must start with http:// or https://")
    if not (math.isfinite(args.tolerance) and args.tolerance >= 0):
        parser.error("--tolerance must be a finite number >= 0")
    sys.exit(report(args.url, args.serving_dir, args.example, args.tolerance))


if __name__ == "__main__":
    main()
