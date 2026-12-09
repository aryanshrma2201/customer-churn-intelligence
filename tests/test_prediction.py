import numpy as np
import pandas as pd
import pytest

from src import config
from src.prediction import (
    artifacts_available, classify_risk, load_bundle, missing_artifacts, predict_batch, predict_customer,
    predict_proba, retention_probability, validate_batch_frame, validate_customer_input,
)
from src.utils import MissingArtifactsError, PredictionError


# ---- risk classification -----------------------------------------------------------
@pytest.mark.parametrize("p,expected", [
    (0.0, "Low Risk"), (0.299, "Low Risk"), (0.30, "Medium Risk"), (0.599, "Medium Risk"),
    (0.60, "High Risk"), (1.0, "High Risk"),
])
def test_default_risk_bands(p, expected):
    assert classify_risk(p) == expected


def test_custom_bands_and_invalid_inputs():
    assert classify_risk(0.45, 0.5, 0.9) == "Low Risk"
    with pytest.raises(ValueError):
        classify_risk(0.5, 0.7, 0.3)
    with pytest.raises(ValueError):
        classify_risk(1.2)


def test_retention_is_one_minus_churn():
    assert retention_probability(0.37) == pytest.approx(0.63)
    assert np.allclose(retention_probability(np.array([0.1, 0.9])), [0.9, 0.1])


# ---- missing artifacts ---------------------------------------------------------------
def test_missing_artifacts_reported(tmp_path):
    assert set(missing_artifacts(tmp_path)) == set(config.REQUIRED_ARTIFACTS)
    assert not artifacts_available(tmp_path)
    with pytest.raises(MissingArtifactsError) as err:
        load_bundle(tmp_path)
    assert config.MODEL_FILENAME in err.value.missing


def test_artifacts_available_after_training(trained_artifacts):
    assert artifacts_available(trained_artifacts)
    for name in (*config.REQUIRED_ARTIFACTS, *config.OPTIONAL_ARTIFACTS):
        assert (trained_artifacts / name).is_file()


# ---- input validation -------------------------------------------------------------------
def test_valid_record_has_no_errors(customer_record):
    assert validate_customer_input(customer_record) == []


@pytest.mark.parametrize("field,value", [
    ("CreditScore", 100), ("Age", 5), ("Balance", -1), ("Geography", "Mars"),
    ("HasCrCard", 3), ("EstimatedSalary", "abc"), ("Gender", None),
])
def test_invalid_values_are_rejected(customer_record, field, value):
    customer_record[field] = value
    assert validate_customer_input(customer_record)


def test_missing_field_rejected(customer_record):
    del customer_record["Age"]
    assert any("Age" in e for e in validate_customer_input(customer_record))


# ---- inference -----------------------------------------------------------------------------
def test_probability_in_unit_interval_and_retention(bundle, customer_record):
    r = predict_customer(bundle, customer_record)
    assert 0.0 <= r.churn_probability <= 1.0
    assert r.retention_probability == pytest.approx(1.0 - r.churn_probability)
    assert r.risk_category in config.RISK_LABELS


def test_threshold_controls_class_but_not_risk(bundle, customer_record):
    low = predict_customer(bundle, customer_record, threshold=0.01)
    high = predict_customer(bundle, customer_record, threshold=0.99)
    assert low.predicted_churn and not high.predicted_churn
    assert low.risk_category == high.risk_category
    with pytest.raises(PredictionError):
        predict_customer(bundle, customer_record, threshold=1.5)


def test_invalid_record_raises_prediction_error(bundle, customer_record):
    customer_record["Age"] = 500
    with pytest.raises(PredictionError):
        predict_customer(bundle, customer_record)


def test_inference_input_matches_training_features(bundle, synthetic_df):
    raw = synthetic_df[list(config.RAW_FEATURES)].head(3)
    processed = bundle.preprocessor.transform(raw)
    assert processed.shape[1] == bundle.metadata["n_features"] == bundle.model.input_shape[1]
    assert len(bundle.metadata["processed_features"]) == processed.shape[1]
    assert not set(config.IDENTIFIER_COLUMNS) & set(bundle.metadata["raw_features"])
    assert config.TARGET_COLUMN not in bundle.metadata["raw_features"]


def test_predict_proba_ignores_extra_columns(bundle, synthetic_df):
    a = predict_proba(bundle, synthetic_df.head(5))
    b = predict_proba(bundle, synthetic_df[list(config.RAW_FEATURES)].head(5))
    assert np.allclose(a, b)
    assert ((a >= 0) & (a <= 1)).all()


# ---- batch ----------------------------------------------------------------------------------
def test_batch_missing_columns(bundle, synthetic_df):
    with pytest.raises(PredictionError, match="Missing required columns"):
        validate_batch_frame(synthetic_df.drop(columns=["Tenure"]), bundle)
    with pytest.raises(PredictionError):
        validate_batch_frame(pd.DataFrame(columns=list(config.RAW_FEATURES)), bundle)


def test_batch_prediction_without_target(bundle, synthetic_df):
    scored, rejected = predict_batch(bundle, synthetic_df.drop(columns=["Exited"]).head(20))
    assert len(scored) == 20 and rejected.empty
    assert "Exited" not in scored.columns
    assert scored["ChurnProbability"].between(0, 1).all()
    assert np.allclose(scored["RetentionProbability"], 1 - scored["ChurnProbability"])
    assert set(scored["RiskCategory"]) <= set(config.RISK_LABELS)


def test_batch_rejects_bad_rows_but_scores_good_ones(bundle, synthetic_df):
    df = synthetic_df.head(10).copy()
    df.loc[df.index[0], "Geography"] = "Mars"
    df.loc[df.index[1], "Age"] = np.nan
    scored, rejected = predict_batch(bundle, df)
    assert len(scored) == 8 and len(rejected) == 2
    assert rejected["Issue"].str.len().gt(0).all()
