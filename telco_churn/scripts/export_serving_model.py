"""Freeze one numbered registered model version into a local serving bundle (TP06 part 1)."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import pandas as pd

from telco_churn.scripts.predict_pipeline import predict_batch
from telco_churn.scripts.train_pipeline import FEATURES, PROJECT_ROOT, TRACKING_URI

MODEL_NAME = "telco-churn"
SELECTED_VERSION = "1"  # Numbered version selected in TP03; aliases can move, numbers cannot.
SERVING_DIR = PROJECT_ROOT / "artifacts" / "serving"
EXAMPLE_PATH = PROJECT_ROOT / "examples" / "customer.json"
THRESHOLD = 0.5


def check_training_environment(model_uri):
    """Stop if this environment differs from the one recorded when the model was logged."""
    flavors = mlflow.models.get_model_info(model_uri).flavors
    expected = {"python": flavors["python_function"]["python_version"]}
    requirements = Path(mlflow.pyfunc.get_model_dependencies(model_uri)).read_text()
    for line in requirements.splitlines():
        if "==" in line:
            name, version = line.strip().split("==", 1)
            expected[name] = version
    current = {"python": platform.python_version()}
    current.update({name: metadata.version(name) for name in expected if name != "python"})
    mismatches = {
        name: {"training": version, "serving": current[name]}
        for name, version in expected.items()
        if current[name] != version
    }
    if mismatches:
        raise SystemExit(f"Serving environment differs from training environment: {mismatches}")
    return expected


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(version, output_dir, example_path):
    mlflow.set_tracking_uri(TRACKING_URI)
    model_version = mlflow.MlflowClient().get_model_version(MODEL_NAME, version)
    model_uri = f"models:/{MODEL_NAME}/{model_version.version}"
    environment = check_training_environment(model_uri)

    pipeline = mlflow.sklearn.load_model(model_uri)
    classes = [int(label) for label in pipeline.classes_]
    if 1 not in classes:
        raise SystemExit(f"Positive class 1 missing from classes_: {classes}")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "pipeline.joblib"
    joblib.dump(pipeline, artifact_path)

    # Reference score: reload the frozen file through the existing TP02 inference code.
    customer = json.loads(example_path.read_text())
    reference = predict_batch(artifact_path, pd.DataFrame([customer])).iloc[0]

    info = {
        "registered_model_name": MODEL_NAME,
        "registered_model_version": model_version.version,
        "model_uri": model_uri,
        "source_run_id": model_version.run_id,
        "logged_model_uri": model_version.source,
        "aliases_at_export": sorted(model_version.aliases),
        "tracking_uri": TRACKING_URI,
        "artifact": artifact_path.name,
        "artifact_sha256": sha256(artifact_path),
        "input_columns": FEATURES,
        "classes": classes,
        "positive_class": 1,
        "positive_class_index": classes.index(1),
        "threshold": THRESHOLD,
        "training_environment": environment,
        "reference_example": example_path.relative_to(PROJECT_ROOT).as_posix(),
        "reference_probability": float(reference["score"]),
        "reference_prediction": int(reference["predicted"]),
    }
    (output_dir / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=SELECTED_VERSION, help="Registered model version")
    parser.add_argument("--output-dir", type=Path, default=SERVING_DIR)
    parser.add_argument("--example", type=Path, default=EXAMPLE_PATH)
    args = parser.parse_args()
    info = export(args.version, args.output_dir, args.example)
    print(f"Froze {info['model_uri']} (run {info['source_run_id']}) to {args.output_dir}")
    print(f"classes_={info['classes']}  positive_class_index={info['positive_class_index']}")
    print(f"Reference class-1 probability: {info['reference_probability']:.6f}")


if __name__ == "__main__":
    main()
