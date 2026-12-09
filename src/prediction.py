"""Inference: artifact loading, input validation, single and batch prediction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from . import config
from .preprocessing import select_features
from .utils import (
    MissingArtifactsError,
    ModelLoadError,
    PredictionError,
    get_logger,
    load_json,
)

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
@dataclass
class ModelBundle:
    """Everything needed for inference."""

    model: Any
    preprocessor: Any
    metadata: dict

    @property
    def default_threshold(self) -> float:
        return float(
            self.metadata.get("decision_threshold", config.DEFAULT_DECISION_THRESHOLD)
        )

    def categories(self, column: str) -> list[str]:
        """Categories learned during training for a categorical column."""
        learned = self.metadata.get("categories", {}).get(column)
        return list(learned) if learned else list(config.DEFAULT_CATEGORIES[column])


def missing_artifacts(directory: Path = config.ARTIFACTS_DIR) -> list[str]:
    """Names of required artifacts that do not exist in ``directory``."""
    return [n for n in config.REQUIRED_ARTIFACTS if not (Path(directory) / n).is_file()]


def artifacts_available(directory: Path = config.ARTIFACTS_DIR) -> bool:
    return not missing_artifacts(directory)


def load_bundle(directory: Path = config.ARTIFACTS_DIR) -> ModelBundle:
    """Load the model, preprocessor and metadata.

    Raises:
        MissingArtifactsError: a required file is absent.
        ModelLoadError: a file exists but cannot be deserialised.
    """
    directory = Path(directory)
    missing = missing_artifacts(directory)
    if missing:
        raise MissingArtifactsError(missing, directory)
    try:
        import keras  # imported lazily: TensorFlow is heavy

        model = keras.models.load_model(directory / config.MODEL_FILENAME, compile=False)
        preprocessor = joblib.load(directory / config.PREPROCESSOR_FILENAME)
        metadata = load_json(directory / config.METADATA_FILENAME)
    except Exception as exc:  # noqa: BLE001 - re-raised as a user-presentable error
        logger.exception("Failed to load model artifacts from %s", directory)
        raise ModelLoadError(
            "The saved model artifacts could not be loaded. They may have been "
            "created with an incompatible library version. Retrain the model with "
            "`python -m src.train`."
        ) from exc
    return ModelBundle(model=model, preprocessor=preprocessor, metadata=metadata)


# --------------------------------------------------------------------------- #
# Risk classification
# --------------------------------------------------------------------------- #
def classify_risk(
    churn_probability: float,
    low_upper: float = config.LOW_RISK_UPPER,
    high_lower: float = config.HIGH_RISK_LOWER,
) -> str:
    """Map a churn probability to a risk band.

    Low: p < ``low_upper``; Medium: ``low_upper`` <= p < ``high_lower``;
    High: p >= ``high_lower``.
    """
    if not 0.0 <= low_upper < high_lower <= 1.0:
        raise ValueError("Risk bands must satisfy 0 <= low_upper < high_lower <= 1")
    if not 0.0 <= churn_probability <= 1.0:
        raise ValueError("churn_probability must be within [0, 1]")
    if churn_probability < low_upper:
        return config.RISK_LABELS[0]
    if churn_probability < high_lower:
        return config.RISK_LABELS[1]
    return config.RISK_LABELS[2]


def retention_probability(churn_probability: float | np.ndarray) -> float | np.ndarray:
    """Complement of the churn probability."""
    return 1.0 - churn_probability


# --------------------------------------------------------------------------- #
# Validation of inputs
# --------------------------------------------------------------------------- #
def validate_customer_input(
    record: Mapping[str, Any], bundle: ModelBundle | None = None
) -> list[str]:
    """Return human-readable validation errors for one customer (empty = valid)."""
    errors: list[str] = []
    for column in config.RAW_FEATURES:
        if column not in record or record[column] is None or record[column] == "":
            errors.append(f"'{column}' is required.")
    if errors:
        return errors

    for column, (low, high) in config.NUMERIC_BOUNDS.items():
        try:
            value = float(record[column])
        except (TypeError, ValueError):
            errors.append(f"'{column}' must be a number.")
            continue
        if not np.isfinite(value) or not low <= value <= high:
            errors.append(f"'{column}' must be between {low:g} and {high:g}.")
    for column in config.BINARY_FEATURES:
        if record[column] not in (0, 1, True, False):
            errors.append(f"'{column}' must be 0 or 1.")
    for column in config.CATEGORICAL_FEATURES:
        allowed = (
            bundle.categories(column) if bundle else list(config.DEFAULT_CATEGORIES[column])
        )
        if str(record[column]) not in allowed:
            errors.append(
                f"'{column}' value '{record[column]}' is not supported "
                f"(expected one of: {', '.join(allowed)})."
            )
    return errors


def validate_batch_frame(
    df: pd.DataFrame, bundle: ModelBundle | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a batch upload into valid rows and rejected rows.

    Returns:
        ``(valid_rows, rejected_rows)``; ``rejected_rows`` has an ``Issue`` column.
        The ``Exited`` column, if present, is ignored.

    Raises:
        PredictionError: if required columns are missing or the frame is empty.
    """
    if df is None or df.empty:
        raise PredictionError("The uploaded file contains no rows.")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in config.RAW_FEATURES if c not in df.columns]
    if missing:
        raise PredictionError("Missing required columns: " + ", ".join(missing))

    issues: list[list[str]] = [[] for _ in range(len(df))]
    for pos, (_, row) in enumerate(df.iterrows()):
        record = {c: row[c] for c in config.RAW_FEATURES}
        for column in config.RAW_FEATURES:
            if pd.isna(record[column]):
                record[column] = None
        for column in config.BINARY_FEATURES:
            try:
                record[column] = int(float(record[column]))
            except (TypeError, ValueError):
                pass
        issues[pos] = validate_customer_input(record, bundle)

    has_issue = np.array([bool(i) for i in issues])
    rejected = df.loc[has_issue].copy()
    rejected["Issue"] = [" ".join(i) for i, bad in zip(issues, has_issue) if bad]
    return df.loc[~has_issue].copy(), rejected


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def predict_proba(bundle: ModelBundle, raw: pd.DataFrame) -> np.ndarray:
    """Churn probabilities for raw customer rows (same pipeline as training)."""
    try:
        features = select_features(raw)
        for column in config.NUMERIC_FEATURES + config.BINARY_FEATURES:
            features[column] = pd.to_numeric(features[column], errors="coerce")
        processed = np.asarray(bundle.preprocessor.transform(features), dtype="float32")
        expected = bundle.metadata.get("n_features")
        if expected is not None and processed.shape[1] != int(expected):
            raise PredictionError(
                f"Feature mismatch: model expects {expected} inputs, got {processed.shape[1]}."
            )
        proba = np.asarray(bundle.model.predict(processed, verbose=0), dtype="float64")
    except PredictionError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise PredictionError(
            "Prediction failed while preprocessing or scoring the input."
        ) from exc
    return np.clip(proba.ravel(), 0.0, 1.0)


@dataclass
class PredictionResult:
    """Result for a single customer."""

    churn_probability: float
    retention_probability: float
    predicted_churn: bool
    status: str
    risk_category: str
    decision_threshold: float


def predict_customer(
    bundle: ModelBundle,
    record: Mapping[str, Any],
    threshold: float | None = None,
    low_upper: float = config.LOW_RISK_UPPER,
    high_lower: float = config.HIGH_RISK_LOWER,
) -> PredictionResult:
    """Validate, score and classify one customer."""
    errors = validate_customer_input(record, bundle)
    if errors:
        raise PredictionError(" ".join(errors))
    threshold = bundle.default_threshold if threshold is None else float(threshold)
    if not 0.0 < threshold < 1.0:
        raise PredictionError("The decision threshold must be between 0 and 1 (exclusive).")
    frame = pd.DataFrame([{c: record[c] for c in config.RAW_FEATURES}])
    churn_p = float(predict_proba(bundle, frame)[0])
    retention_p = float(retention_probability(churn_p))
    predicted = churn_p >= threshold
    return PredictionResult(
        churn_probability=churn_p,
        retention_probability=retention_p,
        predicted_churn=bool(predicted),
        status="Likely to churn" if predicted else "Likely to stay",
        risk_category=classify_risk(churn_p, low_upper, high_lower),
        decision_threshold=threshold,
    )


def predict_batch(
    bundle: ModelBundle,
    df: pd.DataFrame,
    threshold: float | None = None,
    low_upper: float = config.LOW_RISK_UPPER,
    high_lower: float = config.HIGH_RISK_LOWER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score a batch. Returns ``(scored_rows, rejected_rows)``.

    Valid rows keep all their original columns (except ``Exited``, which is
    ignored) plus the prediction columns.
    """
    threshold = bundle.default_threshold if threshold is None else float(threshold)
    valid, rejected = validate_batch_frame(df, bundle)
    if valid.empty:
        return valid, rejected
    proba = predict_proba(bundle, valid)
    scored = valid.drop(columns=[config.TARGET_COLUMN], errors="ignore").copy()
    scored["ChurnProbability"] = proba
    scored["RetentionProbability"] = 1.0 - proba
    scored["PredictedChurn"] = (proba >= threshold).astype(int)
    scored["RiskCategory"] = [classify_risk(p, low_upper, high_lower) for p in proba]
    return scored, rejected
