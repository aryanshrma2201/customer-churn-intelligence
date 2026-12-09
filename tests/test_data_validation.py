import io

import pandas as pd
import pytest

from src import config
from src.data_loader import (
    clean_dataset, find_missing_columns, load_csv, load_and_validate, validate_dataframe, validate_target,
)
from src.utils import DatasetFormatError, DatasetNotFoundError, DatasetValidationError


def test_valid_schema_passes(synthetic_df):
    report = validate_dataframe(synthetic_df)
    assert report.is_valid and not report.missing_columns


def test_missing_column_detection(synthetic_df):
    broken = synthetic_df.drop(columns=["Age", "Balance"])
    assert find_missing_columns(broken, config.REQUIRED_COLUMNS_TRAINING) == ["Age", "Balance"]
    report = validate_dataframe(broken)
    assert not report.is_valid and "Age" in report.errors[0]
    with pytest.raises(DatasetValidationError):
        report.raise_if_invalid()


def test_target_validation_flags_invalid_values(synthetic_df):
    synthetic_df.loc[0, "Exited"] = 2
    synthetic_df.loc[1, "Exited"] = None
    assert validate_target(synthetic_df["Exited"]) == 2
    assert not validate_dataframe(synthetic_df).is_valid


def test_single_class_target_is_error(synthetic_df):
    synthetic_df["Exited"] = 0
    assert any("single class" in e for e in validate_dataframe(synthetic_df).errors)


def test_prediction_input_does_not_require_target(synthetic_df):
    assert validate_dataframe(synthetic_df.drop(columns=["Exited"]), require_target=False).is_valid


def test_missing_values_duplicates_ranges_categories(synthetic_df):
    synthetic_df.loc[0, "Age"] = None
    synthetic_df.loc[1, "CreditScore"] = 5000
    synthetic_df.loc[2, "Geography"] = "Mars"
    synthetic_df = pd.concat([synthetic_df, synthetic_df.iloc[[5]]])
    report = validate_dataframe(synthetic_df)
    assert report.missing_values == {"Age": 1}
    assert report.duplicate_rows == 1
    assert report.out_of_range["CreditScore"] == 1
    assert report.unexpected_categories["Geography"] == ["Mars"]
    assert report.is_valid  # soft problems are warnings


def test_clean_dataset_drops_duplicates_and_bad_targets(synthetic_df):
    dirty = pd.concat([synthetic_df, synthetic_df.iloc[[0]]])
    dirty.loc[dirty.index[3], "Exited"] = 7
    cleaned = clean_dataset(dirty)
    assert len(cleaned) == len(synthetic_df) - 1
    assert set(cleaned["Exited"].unique()) <= {0, 1}


def test_load_csv_errors(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        load_csv(tmp_path / "nope.csv")
    with pytest.raises(DatasetFormatError):
        load_csv(io.StringIO(""))
    with pytest.raises(DatasetFormatError):
        load_csv(io.StringIO("a,b\n"))


def test_load_and_validate_roundtrip(tmp_path, synthetic_df):
    path = tmp_path / "d.csv"
    synthetic_df.to_csv(path, index=False)
    df, report = load_and_validate(path)
    assert len(df) == len(synthetic_df) and report.is_valid
