"""Training script (run intentionally; the dashboard never trains automatically).

Usage (from the project root)::

    python -m src.train                              # default dataset + settings
    python -m src.train --data path/to/file.csv --epochs 100 --batch-size 32
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd

from . import config
from .config import TrainingConfig
from .data_loader import (
    ValidationReport,
    class_distribution,
    clean_dataset,
    load_csv,
    validate_dataframe,
)
from .evaluation import (
    compute_metrics,
    overfitting_report,
    permutation_importance,
    select_threshold_f1,
)
from .model import (
    architecture_summary,
    build_ann,
    predict_probabilities,
    set_global_seed,
    train_ann,
    train_baseline,
)
from .preprocessing import (
    build_preprocessor,
    compute_class_weights,
    fit_transform_splits,
    split_data,
)
from .utils import ChurnAppError, file_sha256, get_logger, save_json

logger = get_logger("churn.train")

IMBALANCE_WARNING_RATE = 0.30  # minority share below this is treated as imbalanced


def _stage(number: int, total: int, message: str, echo: Callable[[str], None]) -> None:
    echo(f"[{number}/{total}] {message}")


def run_training(
    df: pd.DataFrame,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    cfg: TrainingConfig | None = None,
    dataset_info: dict | None = None,
    echo: Callable[[str], None] = print,
    verbose: int = 0,
) -> dict:
    """Train the baseline and the ANN, evaluate both and persist all artifacts.

    Args:
        df: Raw dataset (it is validated and cleaned here).
        artifacts_dir: Output folder.
        cfg: Training configuration (defaults to :class:`TrainingConfig`).
        dataset_info: Optional provenance info (path, sha256) stored in metadata.
        echo: Progress callback (``print`` on the console, UI log elsewhere).
        verbose: Keras verbosity (0 silent, 1 progress bar, 2 one line/epoch).

    Returns:
        The metrics dictionary that was saved to ``metrics.json``.
    """
    cfg = cfg or TrainingConfig()
    artifacts_dir = Path(artifacts_dir)
    total_stages = 9
    set_global_seed(cfg.random_seed)

    # 1-2. Validate + clean -------------------------------------------------------
    _stage(1, total_stages, "Validating dataset schema", echo)
    report: ValidationReport = validate_dataframe(df, require_target=True)
    report.raise_if_invalid()
    for warning in report.warnings:
        echo(f"    warning: {warning}")
    data = clean_dataset(df)
    dist = class_distribution(data)
    echo(
        f"    {dist['total']:,} valid records | churned={dist['churned']:,} "
        f"({dist['churn_rate']:.1%}) | stayed={dist['stayed']:,}"
    )
    if min(dist["churn_rate"], 1 - dist["churn_rate"]) < IMBALANCE_WARNING_RATE:
        echo(
            "    note: the classes are imbalanced -> accuracy alone is misleading; "
            "precision/recall/F1/ROC-AUC are reported and the decision threshold is "
            "tuned on validation data."
        )

    # 3. Split ----------------------------------------------------------------------
    _stage(2, total_stages, "Stratified split (train / validation / test)", echo)
    splits = split_data(
        data, cfg.test_size, cfg.validation_size, random_state=cfg.random_seed
    )
    sizes = splits.sizes()
    echo(f"    sizes: {sizes}")

    # 4. Preprocessing (fit on training split only) --------------------------------------
    _stage(3, total_stages, "Fitting preprocessing on the training split only", echo)
    preprocessor = build_preprocessor(cfg.use_engineered_features)
    X_train, X_val, X_test, feature_names = fit_transform_splits(splits, preprocessor)
    echo(f"    {len(feature_names)} model input features")
    class_weight = compute_class_weights(splits.y_train) if cfg.use_class_weights else None

    y_train = splits.y_train.to_numpy()
    y_val = splits.y_val.to_numpy()
    y_test = splits.y_test.to_numpy()

    # 5. Baseline -------------------------------------------------------------------------
    _stage(4, total_stages, "Training Logistic Regression baseline", echo)
    baseline = train_baseline(X_train, y_train, cfg.random_seed, class_weight)
    base_val_p = predict_probabilities(baseline, X_val)
    base_test_p = predict_probabilities(baseline, X_test)

    # 6. ANN -----------------------------------------------------------------------------
    _stage(5, total_stages, "Training ANN (EarlyStopping / ReduceLROnPlateau / Checkpoint)", echo)
    model = build_ann(X_train.shape[1], cfg)
    history = train_ann(
        model, X_train, y_train, X_val, y_val, cfg, class_weight=class_weight, verbose=verbose
    )
    ann_val_p = predict_probabilities(model, X_val)
    ann_test_p = predict_probabilities(model, X_test)
    echo(f"    trained for {len(history['loss'])} epochs (best weights restored)")

    # 7. Evaluate ---------------------------------------------------------------------------
    _stage(6, total_stages, "Selecting thresholds on VALIDATION data, evaluating on TEST data", echo)
    if cfg.tune_threshold:
        ann_threshold = select_threshold_f1(y_val, ann_val_p)
        base_threshold = select_threshold_f1(y_val, base_val_p)
    else:
        ann_threshold = base_threshold = config.DEFAULT_DECISION_THRESHOLD
    ann_metrics = compute_metrics(y_test, ann_test_p, ann_threshold)
    base_metrics = compute_metrics(y_test, base_test_p, base_threshold)
    ann_at_half = compute_metrics(y_test, ann_test_p, 0.5)
    base_at_half = compute_metrics(y_test, base_test_p, 0.5)
    for name, m in (("ANN", ann_metrics), ("Logistic Regression", base_metrics)):
        echo(
            f"    {name:<20} thr={m['threshold']:.3f} acc={m['accuracy']:.3f} "
            f"prec={m['precision']:.3f} rec={m['recall']:.3f} f1={m['f1']:.3f} "
            f"roc_auc={m['roc_auc']:.3f}"
        )

    # 8. Feature-level analysis (validation data; describes the model, not causality) -------
    _stage(7, total_stages, "Permutation importance on validation data", echo)
    importance = permutation_importance(
        lambda raw: _score_raw(preprocessor, model, raw),
        splits.X_val,
        y_val,
        n_repeats=5,
        seed=cfg.random_seed,
    )

    # 9. Persist -------------------------------------------------------------------------------
    _stage(8, total_stages, f"Saving artifacts to {artifacts_dir}", echo)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifacts_dir / config.MODEL_FILENAME)
    joblib.dump(preprocessor, artifacts_dir / config.PREPROCESSOR_FILENAME)

    categories = {
        col: sorted(str(v) for v in splits.X_train[col].dropna().unique())
        for col in config.CATEGORICAL_FEATURES
    }
    ranges = {
        col: [float(splits.X_train[col].min()), float(splits.X_train[col].max())]
        for col in list(config.NUMERIC_FEATURES)
    }
    metadata = {
        "app": config.UI.app_title,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_threshold": ann_threshold,
        "threshold_selection": (
            "max-F1 on validation data" if cfg.tune_threshold else "fixed default"
        ),
        "raw_features": list(config.RAW_FEATURES),
        "processed_features": feature_names,
        "n_features": len(feature_names),
        "categories": categories,
        "training_feature_ranges": ranges,
        "excluded_columns": list(config.IDENTIFIER_COLUMNS) + [config.TARGET_COLUMN],
        "training_config": cfg.to_dict(),
        "class_weights": class_weight,
        "split_sizes": sizes,
        "class_distribution": dist,
        "dataset": dataset_info or {},
        "validation_warnings": report.warnings,
        "architecture_summary": architecture_summary(model),
        "n_parameters": int(model.count_params()),
        "epochs_run": len(history["loss"]),
        "overfitting_summary": overfitting_report(history),
        "library_versions": _library_versions(),
    }
    metrics = {
        "ann": ann_metrics,
        "baseline": base_metrics,
        "ann_at_0_5": {k: v for k, v in ann_at_half.items() if k != "classification_report"},
        "baseline_at_0_5": {
            k: v for k, v in base_at_half.items() if k != "classification_report"
        },
        "permutation_importance": importance,
        "test_predictions": {
            "y_true": y_test.tolist(),
            "ann_proba": np.round(ann_test_p, 5).tolist(),
            "baseline_proba": np.round(base_test_p, 5).tolist(),
        },
        "evaluated_on": "held-out test split (never used for tuning)",
    }
    save_json(metadata, artifacts_dir / config.METADATA_FILENAME)
    save_json(metrics, artifacts_dir / config.METRICS_FILENAME)
    save_json(history, artifacts_dir / config.HISTORY_FILENAME)
    echo("[9/9] Done. Artifacts saved: model, preprocessor, metadata, metrics, history")
    return metrics


def _score_raw(preprocessor, model, raw: pd.DataFrame) -> np.ndarray:
    processed = np.asarray(preprocessor.transform(raw), dtype="float32")
    return predict_probabilities(model, processed)


def _library_versions() -> dict[str, str]:
    import keras
    import sklearn

    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "keras": keras.__version__,
    }
    try:
        import tensorflow as tf

        versions["tensorflow"] = tf.__version__
    except ImportError:  # keras may run on another backend
        pass
    return versions


def train_from_path(
    dataset_path: Path,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    cfg: TrainingConfig | None = None,
    echo: Callable[[str], None] = print,
    verbose: int = 0,
) -> dict:
    """Load a CSV from disk (with provenance info) and train."""
    dataset_path = Path(dataset_path)
    echo(f"Loading dataset: {dataset_path}")
    df = load_csv(dataset_path)
    info = {"path": str(dataset_path.name), "sha256": file_sha256(dataset_path), "rows_raw": len(df)}
    return run_training(df, artifacts_dir, cfg, info, echo, verbose)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train the churn ANN and baseline.")
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATASET_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=config.ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument("--dropout", type=float, default=defaults.dropout_rate)
    parser.add_argument("--class-weights", action="store_true", help="use balanced class weights")
    parser.add_argument("--no-engineered-features", action="store_true")
    parser.add_argument("--no-threshold-tuning", action="store_true")
    parser.add_argument("--verbose", type=int, default=0, choices=(0, 1, 2))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _parse_args(argv)
    cfg = TrainingConfig(
        random_seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout,
        use_class_weights=args.class_weights,
        use_engineered_features=not args.no_engineered_features,
        tune_threshold=not args.no_threshold_tuning,
    )
    try:
        train_from_path(args.data, args.artifacts_dir, cfg, verbose=args.verbose)
    except ChurnAppError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
