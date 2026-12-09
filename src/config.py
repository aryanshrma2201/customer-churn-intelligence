"""Central configuration: paths, column definitions, thresholds, model settings.

Everything tunable lives here so that the training script, the inference code and
the Streamlit UI agree on the same values.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (always resolved from the project root, never from the CWD)
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

# The default dataset path can be overridden with an environment variable.
DEFAULT_DATASET_PATH: Path = Path(
    os.environ.get("CHURN_DATASET_PATH", DATA_DIR / "Churn_Modelling.csv")
)

MODEL_FILENAME = "ann_model.keras"
PREPROCESSOR_FILENAME = "preprocessor.joblib"
METADATA_FILENAME = "metadata.json"
METRICS_FILENAME = "metrics.json"
HISTORY_FILENAME = "training_history.json"

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    MODEL_FILENAME,
    PREPROCESSOR_FILENAME,
    METADATA_FILENAME,
)
OPTIONAL_ARTIFACTS: tuple[str, ...] = (METRICS_FILENAME, HISTORY_FILENAME)

# --------------------------------------------------------------------------- #
# Dataset schema
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "Exited"
VALID_TARGET_VALUES: tuple[int, ...] = (0, 1)
IDENTIFIER_COLUMNS: tuple[str, ...] = ("RowNumber", "CustomerId", "Surname")

NUMERIC_FEATURES: tuple[str, ...] = (
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
)
BINARY_FEATURES: tuple[str, ...] = ("HasCrCard", "IsActiveMember")
CATEGORICAL_FEATURES: tuple[str, ...] = ("Geography", "Gender")

# Raw predictor columns, in the exact order the preprocessor expects them.
RAW_FEATURES: tuple[str, ...] = (
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
)
REQUIRED_COLUMNS_TRAINING: tuple[str, ...] = RAW_FEATURES + (TARGET_COLUMN,)

# Engineered (stateless, leakage-free) features appended by the preprocessor.
ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "BalanceSalaryRatio",
    "TenureAgeRatio",
)
ENGINEERED_BINARY_FEATURES: tuple[str, ...] = ("HasZeroBalance",)

# Hard bounds used to validate numeric inputs (business-plausible ranges; they
# are intentionally wider than the observed range of the public dataset).
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "CreditScore": (300, 900),
    "Age": (18, 100),
    "Tenure": (0, 50),
    "Balance": (0.0, 10_000_000.0),
    "NumOfProducts": (1, 10),
    "EstimatedSalary": (0.0, 5_000_000.0),
}

# Categories seen in the public dataset; the trained preprocessor stores the
# categories it actually learned, which take precedence at inference time.
DEFAULT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Geography": ("France", "Germany", "Spain"),
    "Gender": ("Female", "Male"),
}

# --------------------------------------------------------------------------- #
# Risk classification (initial business rules, NOT universal standards)
# --------------------------------------------------------------------------- #
LOW_RISK_UPPER = 0.30  # churn probability below this -> Low Risk
HIGH_RISK_LOWER = 0.60  # churn probability at/above this -> High Risk
DEFAULT_DECISION_THRESHOLD = 0.50
RISK_LABELS: tuple[str, str, str] = ("Low Risk", "Medium Risk", "High Risk")

# --------------------------------------------------------------------------- #
# Training configuration
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42


@dataclass
class TrainingConfig:
    """Hyper-parameters and options for one training run (stored in metadata)."""

    random_seed: int = RANDOM_SEED
    test_size: float = 0.20  # held-out test set (never used for tuning)
    validation_size: float = 0.20  # fraction of the non-test data used for validation
    hidden_units: tuple[int, ...] = (64, 32, 16)
    dropout_rate: float = 0.20
    l2_strength: float = 1e-4
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 32
    early_stopping_patience: int = 15
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    min_learning_rate: float = 1e-6
    use_class_weights: bool = False
    use_engineered_features: bool = True
    tune_threshold: bool = True  # pick decision threshold on VALIDATION data

    def to_dict(self) -> dict:
        data = asdict(self)
        data["hidden_units"] = list(self.hidden_units)
        return data


@dataclass
class UiSettings:
    """Presentation constants for the dashboard."""

    app_title: str = "Customer Churn Intelligence"
    app_subtitle: str = "ANN-Powered Customer Retention Analytics"
    app_icon: str = "🧠"
    age_bins: tuple[int, ...] = (17, 25, 35, 45, 55, 65, 120)
    age_labels: tuple[str, ...] = ("18-25", "26-35", "36-45", "46-55", "56-65", "65+")
    credit_bins: tuple[int, ...] = (299, 500, 580, 670, 740, 1000)
    credit_labels: tuple[str, ...] = (
        "300-500",
        "501-580",
        "581-670",
        "671-740",
        "741+",
    )
    table_page_sizes: tuple[int, ...] = field(default=(10, 25, 50, 100))


UI = UiSettings()
