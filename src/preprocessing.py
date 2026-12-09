"""Reusable preprocessing: feature selection, feature engineering, encoding, scaling.

The returned object is a single scikit-learn ``Pipeline`` that is fitted **only on
training data** and saved with joblib, so training and inference share exactly the
same transformations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config
from .utils import PredictionError


# --------------------------------------------------------------------------- #
# Feature selection / engineering (stateless -> cannot leak)
# --------------------------------------------------------------------------- #
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the predictor columns, in the canonical order.

    Identifier columns and the target are never included.

    Raises:
        PredictionError: if any required predictor column is missing.
    """
    missing = [c for c in config.RAW_FEATURES if c not in df.columns]
    if missing:
        raise PredictionError("Missing required feature columns: " + ", ".join(missing))
    return df.loc[:, list(config.RAW_FEATURES)].copy()


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append row-wise engineered features (no statistics are learned).

    - ``BalanceSalaryRatio``: balance relative to estimated salary
    - ``TenureAgeRatio``: share of the customer's life spent as a customer
    - ``HasZeroBalance``: 1 if the account balance is exactly zero
    """
    out = frame.copy()
    balance = pd.to_numeric(out["Balance"], errors="coerce")
    salary = pd.to_numeric(out["EstimatedSalary"], errors="coerce")
    tenure = pd.to_numeric(out["Tenure"], errors="coerce")
    age = pd.to_numeric(out["Age"], errors="coerce")
    out["BalanceSalaryRatio"] = balance / (salary + 1.0)
    out["TenureAgeRatio"] = tenure / age.where(age > 0)
    out["HasZeroBalance"] = (balance == 0).astype(float).where(balance.notna())
    return out


def _identity(frame: pd.DataFrame) -> pd.DataFrame:
    return frame


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def build_preprocessor(use_engineered_features: bool = True) -> Pipeline:
    """Create the (unfitted) preprocessing pipeline.

    Steps:
        1. optional engineered features (stateless)
        2. numeric  -> median imputation -> StandardScaler
        3. binary   -> most-frequent imputation (kept as 0/1)
        4. category -> most-frequent imputation -> OneHotEncoder(ignore unknown)
    """
    numeric = list(config.NUMERIC_FEATURES)
    binary = list(config.BINARY_FEATURES)
    if use_engineered_features:
        numeric += list(config.ENGINEERED_NUMERIC_FEATURES)
        binary += list(config.ENGINEERED_BINARY_FEATURES)

    transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "binary",
                SimpleImputer(strategy="most_frequent"),
                binary,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(config.CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="default")
    engineer = (
        FunctionTransformer(add_engineered_features, validate=False)
        if use_engineered_features
        else FunctionTransformer(_identity, validate=False)
    )
    return Pipeline([("engineer", engineer), ("transform", transformer)])


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Names of the columns produced by a *fitted* preprocessing pipeline."""
    return [str(n) for n in preprocessor.named_steps["transform"].get_feature_names_out()]


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
@dataclass
class DataSplits:
    """Stratified train / validation / test partitions (raw, un-transformed)."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.X_train),
            "validation": len(self.X_val),
            "test": len(self.X_test),
        }


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = config.RANDOM_SEED,
) -> DataSplits:
    """Stratified split into train / validation / test.

    1. ``test_size`` (default 20%) is set aside as an untouched test set.
    2. ``validation_size`` of the remainder (default 20% -> 16% overall) becomes the
       validation set used for early stopping and threshold selection.
    3. The rest (64% overall) is the training set. The preprocessor is fitted on
       this training set only.
    """
    if config.TARGET_COLUMN not in df.columns:
        raise PredictionError(f"Target column '{config.TARGET_COLUMN}' not found.")
    X = select_features(df)
    y = df[config.TARGET_COLUMN].astype(int)

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=validation_size,
        stratify=y_rest,
        random_state=random_state,
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def fit_transform_splits(
    splits: DataSplits, preprocessor: Pipeline
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Fit on the training split only, then transform train / validation / test."""
    X_train = preprocessor.fit_transform(splits.X_train)
    X_val = preprocessor.transform(splits.X_val)
    X_test = preprocessor.transform(splits.X_test)
    return (
        np.asarray(X_train, dtype="float32"),
        np.asarray(X_val, dtype="float32"),
        np.asarray(X_test, dtype="float32"),
        get_feature_names(preprocessor),
    )


def compute_class_weights(y: pd.Series) -> dict[int, float]:
    """'Balanced' class weights computed from the training labels only."""
    counts = y.value_counts()
    total, n_classes = len(y), len(counts)
    return {int(cls): float(total / (n_classes * n)) for cls, n in counts.items()}
