"""Tests for the documented TP02 input parsing and preprocessing contract."""

import numpy as np
import pytest

from telco_churn.scripts.train_pipeline import parse_features


def test_missing_required_feature_is_rejected(sample_features):
    """A removed feature must fail visibly instead of silently changing inputs."""
    broken = sample_features.drop(columns=["Contract"])

    with pytest.raises(KeyError, match="Contract"):
        parse_features(broken)


def test_missing_numeric_and_unknown_category_are_supported(fitted_pipeline, sample_features):
    """Documented imputation and unknown-category handling must permit prediction."""
    varied = sample_features.copy()
    unseen_contract = "Five year"
    assert unseen_contract not in set(sample_features["Contract"])
    varied.loc[0, "MonthlyCharges"] = np.nan
    varied.loc[1, "Contract"] = unseen_contract

    probabilities = fitted_pipeline.predict_proba(parse_features(varied))

    assert probabilities.shape[0] == len(varied)
    assert np.isfinite(probabilities).all()
