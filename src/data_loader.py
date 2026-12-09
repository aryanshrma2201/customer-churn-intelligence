"""Dataset loading, validation and light cleaning.

Validation is *reporting-first*: :func:`validate_dataframe` never mutates data and
returns a :class:`ValidationReport`. Hard problems (missing columns, invalid target
values, empty data) are ``errors``; soft problems (missing values, duplicates,
out-of-range numbers, unseen categories) are ``warnings``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterable

import pandas as pd

from . import config
from .utils import (
    DatasetFormatError,
    DatasetNotFoundError,
    DatasetValidationError,
    get_logger,
)

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Outcome of validating a dataset against the expected schema."""

    n_rows: int = 0
    n_columns: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    invalid_target_rows: int = 0
    out_of_range: dict[str, int] = field(default_factory=dict)
    unexpected_categories: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise DatasetValidationError("; ".join(self.errors))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_csv(source: str | Path | IO) -> pd.DataFrame:
    """Read a CSV from a path or file-like object into a DataFrame.

    Raises:
        DatasetNotFoundError: the path does not exist.
        DatasetFormatError: the file is not a readable, non-empty CSV.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DatasetNotFoundError(
                f"Dataset not found at '{path}'. Place Churn_Modelling.csv in the "
                "data/ folder (see data/README.md) or upload a CSV in the sidebar."
            )
        label = str(path)
    else:
        label = getattr(source, "name", "uploaded file")

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DatasetFormatError(f"'{label}' is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.warning("CSV parse failure for %s: %s", label, exc)
        raise DatasetFormatError(
            f"'{label}' is not a valid CSV file (parsing failed)."
        ) from exc

    if df.empty:
        raise DatasetFormatError(f"'{label}' contains no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def find_missing_columns(df: pd.DataFrame, required: Iterable[str]) -> list[str]:
    """Return required columns that are absent from ``df`` (order preserved)."""
    present = set(df.columns)
    return [col for col in required if col not in present]


def validate_target(series: pd.Series) -> int:
    """Return the number of rows whose target is not a valid 0/1 value."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.isin(config.VALID_TARGET_VALUES)
    return int((~valid).sum())


def validate_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    known_categories: dict[str, Iterable[str]] | None = None,
) -> ValidationReport:
    """Validate ``df`` against the expected schema without modifying it.

    Args:
        df: Dataset (training data or batch-prediction input).
        require_target: ``True`` for training data, ``False`` for prediction input.
        known_categories: Allowed categories per categorical column. Defaults to
            the categories of the public dataset.
    """
    report = ValidationReport(n_rows=len(df), n_columns=df.shape[1])

    if df.empty:
        report.errors.append("The dataset has no rows.")
        return report

    required = (
        config.REQUIRED_COLUMNS_TRAINING if require_target else config.RAW_FEATURES
    )
    report.missing_columns = find_missing_columns(df, required)
    if report.missing_columns:
        report.errors.append(
            "Missing required columns: " + ", ".join(report.missing_columns)
        )

    # Target ------------------------------------------------------------------
    if require_target and config.TARGET_COLUMN in df.columns:
        report.invalid_target_rows = validate_target(df[config.TARGET_COLUMN])
        if report.invalid_target_rows:
            report.errors.append(
                f"{report.invalid_target_rows} row(s) have an invalid "
                f"'{config.TARGET_COLUMN}' value (expected only 0 or 1)."
            )
        else:
            n_classes = pd.to_numeric(df[config.TARGET_COLUMN]).nunique()
            if n_classes < 2:
                report.errors.append(
                    f"'{config.TARGET_COLUMN}' contains a single class; at least "
                    "two classes are required to train a classifier."
                )

    # Missing values (reported, imputed later inside the pipeline) --------------
    columns_to_check = [c for c in required if c in df.columns]
    missing = df[columns_to_check].isna().sum()
    report.missing_values = {c: int(n) for c, n in missing.items() if n > 0}
    if report.missing_values:
        report.warnings.append(
            "Missing values found (will be imputed inside the pipeline): "
            + ", ".join(f"{c}={n}" for c, n in report.missing_values.items())
        )

    # Duplicates ---------------------------------------------------------------
    report.duplicate_rows = int(df.duplicated().sum())
    if report.duplicate_rows:
        report.warnings.append(f"{report.duplicate_rows} duplicate row(s) found.")

    # Numeric ranges and types ---------------------------------------------------
    for column, (low, high) in config.NUMERIC_BOUNDS.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        non_numeric = int(numeric.isna().sum() - df[column].isna().sum())
        bad = int(((numeric < low) | (numeric > high)).sum()) + non_numeric
        if bad:
            report.out_of_range[column] = bad
    for column in config.BINARY_FEATURES:
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        bad = int((~numeric.isin([0, 1]) & df[column].notna()).sum())
        if bad:
            report.out_of_range[column] = bad
    if report.out_of_range:
        report.warnings.append(
            "Values outside the expected range or type: "
            + ", ".join(f"{c}={n}" for c, n in report.out_of_range.items())
        )

    # Categories -----------------------------------------------------------------
    allowed = {k: set(v) for k, v in (known_categories or config.DEFAULT_CATEGORIES).items()}
    for column in config.CATEGORICAL_FEATURES:
        if column not in df.columns:
            continue
        seen = set(df[column].dropna().astype(str).unique())
        unexpected = sorted(seen - allowed.get(column, seen))
        if unexpected:
            report.unexpected_categories[column] = unexpected
            report.warnings.append(
                f"Unexpected values in '{column}': {', '.join(unexpected[:5])}"
            )

    return report


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return the dataset's *valid customer records* for analysis and training.

    - drops exact duplicate rows,
    - coerces numeric columns (non-numeric values become NaN and are imputed in
      the preprocessing pipeline, not here),
    - drops rows whose target is missing or not 0/1.

    Missing predictor values are deliberately kept: imputation statistics must be
    learned from the training split only.
    """
    cleaned = df.drop_duplicates().copy()
    numeric_cols = list(config.NUMERIC_FEATURES) + list(config.BINARY_FEATURES)
    for column in numeric_cols:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    if config.TARGET_COLUMN in cleaned.columns:
        target = pd.to_numeric(cleaned[config.TARGET_COLUMN], errors="coerce")
        keep = target.isin(config.VALID_TARGET_VALUES)
        cleaned = cleaned.loc[keep].copy()
        cleaned[config.TARGET_COLUMN] = target.loc[keep].astype(int)
    for column in config.CATEGORICAL_FEATURES:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].astype("object").where(
                cleaned[column].notna(), None
            )
            cleaned[column] = cleaned[column].map(
                lambda v: str(v).strip() if v is not None else None
            )
    return cleaned.reset_index(drop=True)


def load_and_validate(
    source: str | Path | IO,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Load, validate (raising on hard errors) and clean a training dataset."""
    raw = load_csv(source)
    report = validate_dataframe(raw, require_target=True)
    report.raise_if_invalid()
    return clean_dataset(raw), report


def class_distribution(df: pd.DataFrame) -> dict[str, float]:
    """Counts and churn rate of the target, used to judge class imbalance."""
    counts = df[config.TARGET_COLUMN].value_counts().to_dict()
    total = int(sum(counts.values()))
    churned = int(counts.get(1, 0))
    return {
        "total": total,
        "stayed": int(counts.get(0, 0)),
        "churned": churned,
        "churn_rate": churned / total if total else 0.0,
    }
