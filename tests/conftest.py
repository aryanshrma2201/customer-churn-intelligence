"""Shared fixtures. All data here is SYNTHETIC and used only for unit tests;
it is never the real training dataset."""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import pytest

from src import config
from src.config import TrainingConfig


def make_synthetic_customers(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Small synthetic frame with the real schema (a learnable churn signal)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "RowNumber": np.arange(1, n + 1),
            "CustomerId": 15_000_000 + np.arange(n),
            "Surname": [f"Name{i}" for i in range(n)],
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Germany", "Spain"], n),
            "Gender": rng.choice(["Female", "Male"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 11, n),
            "Balance": np.where(rng.random(n) < 0.3, 0.0, rng.uniform(1e3, 2e5, n)),
            "NumOfProducts": rng.integers(1, 5, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(1e4, 2e5, n),
        }
    )
    logit = 0.07 * (df["Age"] - 45) - 0.9 * df["IsActiveMember"] + 0.6 * (df["Geography"] == "Germany") - 0.8
    df["Exited"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture()
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_customers()


@pytest.fixture()
def customer_record() -> dict:
    return {
        "CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 40, "Tenure": 5,
        "Balance": 60000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1,
        "EstimatedSalary": 100000.0,
    }


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory):
    """Train a tiny model on synthetic data into a temp folder (a few seconds)."""
    from src.train import run_training

    out = tmp_path_factory.mktemp("artifacts")
    cfg = TrainingConfig(epochs=3, hidden_units=(8, 4), early_stopping_patience=2)
    run_training(make_synthetic_customers(600, seed=1), out, cfg, echo=lambda *_: None)
    return out


@pytest.fixture(scope="session")
def bundle(trained_artifacts):
    from src.prediction import load_bundle

    return load_bundle(trained_artifacts)
