"""Model evaluation: metrics, threshold selection and permutation importance.

All functions work on plain arrays/DataFrames so they can be unit tested without
TensorFlow. The test set must only be passed to :func:`compute_metrics` *after* the
decision threshold has been chosen on validation data.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config


def compute_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> dict:
    """Compute the full metric set at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype="float64")
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, y_proba)) if both_classes else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Stayed", "Churned"],
            output_dict=True,
            zero_division=0,
        ),
        "n_samples": int(len(y_true)),
    }


def select_threshold_f1(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Pick the decision threshold that maximises F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return config.DEFAULT_DECISION_THRESHOLD
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0
    )
    return float(thresholds[int(np.argmax(f1))])


def overfitting_report(history: dict[str, list[float]]) -> dict:
    """Summarise the train/validation gap from a Keras history dict."""
    if not history or "loss" not in history or "val_loss" not in history:
        return {}
    val_loss = np.asarray(history["val_loss"])
    best_epoch = int(np.argmin(val_loss))
    summary = {
        "epochs_run": len(val_loss),
        "best_epoch": best_epoch + 1,
        "train_loss_at_best": float(history["loss"][best_epoch]),
        "val_loss_at_best": float(val_loss[best_epoch]),
        "loss_gap_at_best": float(val_loss[best_epoch] - history["loss"][best_epoch]),
    }
    if "accuracy" in history and "val_accuracy" in history:
        summary["accuracy_gap_at_best"] = float(
            history["accuracy"][best_epoch] - history["val_accuracy"][best_epoch]
        )
    return summary


def permutation_importance(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: np.ndarray,
    n_repeats: int = 5,
    seed: int = config.RANDOM_SEED,
) -> list[dict]:
    """Drop in ROC-AUC when one raw feature is shuffled (validation data).

    ``predict_fn`` maps a raw feature DataFrame to churn probabilities, so the
    full preprocessing pipeline is part of the measured model. This describes what
    the *model* relies on; it does not show that a feature *causes* churn.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    baseline = roc_auc_score(y, predict_fn(X))
    results: list[dict] = []
    for column in X.columns:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            drops.append(baseline - roc_auc_score(y, predict_fn(shuffled)))
        results.append(
            {
                "feature": column,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )
    return sorted(results, key=lambda r: r["importance_mean"], reverse=True)
