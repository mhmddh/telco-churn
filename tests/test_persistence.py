"""Tests for current-process serialization of the complete fitted pipeline."""

import joblib
import numpy as np

from telco_churn.scripts.train_pipeline import parse_features


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    """A saved complete pipeline must preserve both labels and probability scores."""
    artifact = tmp_path / "pipeline.joblib"
    features = parse_features(sample_features)
    before_labels = fitted_pipeline.predict(features)
    before_scores = fitted_pipeline.predict_proba(features)

    joblib.dump(fitted_pipeline, artifact)
    loaded = joblib.load(artifact)

    np.testing.assert_array_equal(before_labels, loaded.predict(features))
    np.testing.assert_allclose(before_scores, loaded.predict_proba(features), rtol=0, atol=1e-12)
