import numpy as np
import plotly.graph_objects as go
import pytest

from src import visualization as viz

THEME = viz.get_theme("Aurora")


def test_kpis_use_data(synthetic_df):
    k = viz.kpis(synthetic_df)
    assert k["total"] == len(synthetic_df)
    assert k["churned"] == int(synthetic_df["Exited"].sum())
    assert k["churn_rate"] + k["retention_rate"] == pytest.approx(100.0)


def test_churn_rate_table(synthetic_df):
    t = viz.churn_rate_table(viz.prepare_frame(synthetic_df), "Geography")
    assert t["customers"].sum() == len(synthetic_df)
    assert t["churn_rate"].between(0, 100).all()


@pytest.mark.parametrize("name", list(viz.THEMES))
def test_all_themes_build_charts(synthetic_df, name):
    theme, df = viz.get_theme(name), viz.prepare_frame(synthetic_df)
    figs = [
        viz.fig_churn_donut(df, theme), viz.fig_churn_rate_bar(df, "AgeGroup", theme, "t"),
        viz.fig_count_by_status(df, "NumOfProducts", theme, "t"), viz.fig_histogram_by_status(df, "Age", theme, "t"),
        viz.fig_box_by_status(df, "Balance", theme, "t"), viz.fig_share_donut(df, "Geography", theme, "t"),
        viz.fig_distribution(df, "CreditScore", theme, "t"),
    ]
    assert all(isinstance(f, go.Figure) for f in figs)


def test_empty_filter_results_do_not_crash(synthetic_df):
    empty = viz.prepare_frame(synthetic_df).iloc[0:0]
    assert isinstance(viz.fig_churn_donut(empty, THEME), go.Figure)
    assert isinstance(viz.fig_churn_rate_bar(empty, "Geography", THEME, "t"), go.Figure)


def test_model_charts():
    y = np.array([0, 0, 1, 1, 0, 1]); p = np.array([0.1, 0.4, 0.7, 0.9, 0.2, 0.3])
    series = {"A": (y, p), "B": (y, 1 - p)}
    assert isinstance(viz.fig_roc(series, THEME), go.Figure)
    assert isinstance(viz.fig_pr(series, THEME), go.Figure)
    assert isinstance(viz.fig_confusion_matrix([[2, 1], [0, 3]], THEME), go.Figure)
    assert isinstance(viz.fig_probability_distribution(y, p, 0.5, THEME), go.Figure)
    assert isinstance(viz.fig_risk_gauge(0.4, 0.34, 0.3, 0.6, THEME), go.Figure)
    assert isinstance(viz.fig_history({"loss": [1, .5], "val_loss": [1, .6]}, "loss", THEME, "t"), go.Figure)
