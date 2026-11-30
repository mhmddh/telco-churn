"""Small, synthetic fixtures for TP04 behavior tests."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.scripts.train_pipeline import build_pipeline, parse_features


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
