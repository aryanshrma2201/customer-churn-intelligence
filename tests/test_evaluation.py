import numpy as np
import pandas as pd
import pytest

from src.evaluation import compute_metrics, overfitting_report, permutation_importance, select_threshold_f1


def test_metrics_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_metrics_known_confusion_matrix():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.6, 0.1, 0.2, 0.9, 0.3])
    m = compute_metrics(y, p, 0.5)
    assert m["confusion_matrix"] == [[2, 1], [1, 1]]
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)


def test_threshold_selected_on_given_data_maximises_f1():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.45, 0.5, 0.9])
    t = select_threshold_f1(y, p)
    assert compute_metrics(y, p, t)["f1"] == 1.0


def test_overfitting_report():
    h = {"loss": [0.6, 0.4, 0.3], "val_loss": [0.6, 0.45, 0.5], "accuracy": [0.7, 0.8, 0.85], "val_accuracy": [0.7, 0.78, 0.75]}
    r = overfitting_report(h)
    assert r["best_epoch"] == 2 and r["loss_gap_at_best"] == pytest.approx(0.05)
    assert overfitting_report({}) == {}


def test_permutation_importance_finds_the_informative_feature():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=500), "noise": rng.normal(size=500)})
    y = (X["signal"] > 0).astype(int).to_numpy()
    imp = permutation_importance(lambda d: 1 / (1 + np.exp(-4 * d["signal"].to_numpy())), X, y, n_repeats=3)
    assert imp[0]["feature"] == "signal" and imp[0]["importance_mean"] > 0.3
    assert abs(imp[1]["importance_mean"]) < 1e-9
