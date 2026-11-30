"""Tests for prediction probability behavior."""

import numpy as np

from telco_churn.scripts.train_pipeline import parse_features


def test_probability_contract_uses_the_class_one_column(fitted_pipeline, sample_features):
    """Probabilities must be finite, normalized and selected via classes_, not position."""
    probabilities = fitted_pipeline.predict_proba(parse_features(sample_features))
    positive_column = list(fitted_pipeline.classes_).index(1)
    positive_scores = probabilities[:, positive_column]

    assert probabilities.shape == (len(sample_features), len(fitted_pipeline.classes_))
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(positive_scores, probabilities[:, positive_column])
