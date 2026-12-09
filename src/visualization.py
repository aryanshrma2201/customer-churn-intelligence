"""Plotly figure builders and colour themes (no Streamlit imports).

Design rules: two stable colours for the two outcomes (Retained / Churned) in every
chart, a single y-scale per chart, thin marks, recessive grid, legends for
multi-series charts and hover tooltips everywhere.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config

# --------------------------------------------------------------------------- #
# Themes
# --------------------------------------------------------------------------- #
THEMES: dict[str, dict[str, str]] = {
    "Aurora": {
        "bg": "#0B1026",
        "panel": "#141B3D",
        "border": "#273166",
        "text": "#EEF1FF",
        "muted": "#A3ADD6",
        "grid": "#222B58",
        "primary": "#8B5CF6",
        "secondary": "#22D3EE",
        "churned": "#B794F6",
        "retained": "#22D3EE",
    },
    "Ocean": {
        "bg": "#07131F",
        "panel": "#0F2236",
        "border": "#1F3C5A",
        "text": "#EAF4FF",
        "muted": "#9DB4CC",
        "grid": "#1A3249",
        "primary": "#3B82F6",
        "secondary": "#2DD4BF",
        "churned": "#FB923C",
        "retained": "#2DD4BF",
    },
    "Sunset": {
        "bg": "#150B1F",
        "panel": "#22132F",
        "border": "#43245C",
        "text": "#FFF1F7",
        "muted": "#C9A9C4",
        "grid": "#33194A",
        "primary": "#F472B6",
        "secondary": "#FBBF24",
        "churned": "#F472B6",
        "retained": "#38BDF8",
    },
}
DEFAULT_THEME = "Aurora"
RISK_COLORS = {"Low Risk": "#34D399", "Medium Risk": "#FBBF24", "High Risk": "#F87171"}
STATUS_LABELS = {0: "Retained", 1: "Churned"}
FONT_FAMILY = "Inter, 'Segoe UI', system-ui, sans-serif"


def get_theme(name: str | None) -> dict[str, str]:
    """Return a theme by name, falling back to the default."""
    return THEMES.get(name or DEFAULT_THEME, THEMES[DEFAULT_THEME])


def status_colors(theme: Mapping[str, str]) -> dict[str, str]:
    return {"Retained": theme["retained"], "Churned": theme["churned"]}


def style_figure(
    fig: go.Figure,
    theme: Mapping[str, str],
    title: str | None = None,
    height: int = 340,
    legend: bool = True,
) -> go.Figure:
    """Apply the shared dark layout to a figure."""
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15}}
        if title
        else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_FAMILY, "color": theme["text"], "size": 12},
        margin={"l": 8, "r": 8, "t": 48 if title else 16, "b": 8},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "right",
            "x": 1,
            "font": {"color": theme["muted"]},
            "title": {"text": ""},
        },
        hoverlabel={"bgcolor": theme["panel"], "bordercolor": theme["border"],
                    "font": {"color": theme["text"]}},
        bargap=0.35,
    )
    fig.update_xaxes(
        gridcolor=theme["grid"], zerolinecolor=theme["grid"], linecolor=theme["border"],
        tickfont={"color": theme["muted"]}, title_font={"color": theme["muted"]},
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=theme["grid"], zerolinecolor=theme["grid"], linecolor="rgba(0,0,0,0)",
        tickfont={"color": theme["muted"]}, title_font={"color": theme["muted"]},
        automargin=True,
    )
    return fig


def empty_figure(theme: Mapping[str, str], message: str = "No data to display") -> go.Figure:
    """A placeholder figure used when a filter leaves no rows."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 14, "color": theme["muted"]})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style_figure(fig, theme, legend=False, height=260)


# --------------------------------------------------------------------------- #
# Data preparation for charts
# --------------------------------------------------------------------------- #
def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add display columns: Status, AgeGroup, CreditBand."""
    out = df.copy()
    out["Status"] = out[config.TARGET_COLUMN].map(STATUS_LABELS)
    if "Age" in out.columns:
        out["AgeGroup"] = pd.cut(
            out["Age"], bins=list(config.UI.age_bins), labels=list(config.UI.age_labels)
        )
    if "CreditScore" in out.columns:
        out["CreditBand"] = pd.cut(
            out["CreditScore"], bins=list(config.UI.credit_bins),
            labels=list(config.UI.credit_labels),
        )
    return out


def churn_rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churned count and churn rate (%) per value of ``column``."""
    grouped = df.groupby(column, observed=True)[config.TARGET_COLUMN]
    table = grouped.agg(customers="size", churned="sum").reset_index()
    table["churn_rate"] = table["churned"] / table["customers"] * 100
    if not isinstance(df[column].dtype, pd.CategoricalDtype):
        table = table.sort_values(column)
    table[column] = table[column].astype(str)
    return table


def kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline numbers computed from the dataset."""
    total = int(len(df))
    churned = int(df[config.TARGET_COLUMN].sum())
    stayed = total - churned
    return {
        "total": total,
        "churned": churned,
        "stayed": stayed,
        "churn_rate": churned / total * 100 if total else 0.0,
        "retention_rate": stayed / total * 100 if total else 0.0,
    }


# --------------------------------------------------------------------------- #
# EDA charts
# --------------------------------------------------------------------------- #
def fig_churn_donut(df: pd.DataFrame, theme: Mapping[str, str], title: str = "Churn distribution") -> go.Figure:
    if df.empty:
        return empty_figure(theme)
    counts = df[config.TARGET_COLUMN].map(STATUS_LABELS).value_counts()
    colors = status_colors(theme)
    fig = go.Figure(
        go.Pie(
            labels=list(counts.index), values=list(counts.values), hole=0.62, sort=False,
            marker={"colors": [colors[l] for l in counts.index],
                    "line": {"color": theme["bg"], "width": 3}},
            textinfo="percent", textfont={"color": theme["bg"], "size": 13},
            hovertemplate="%{label}: %{value:,} customers (%{percent})<extra></extra>",
        )
    )
    return style_figure(fig, theme, title)


def fig_churn_rate_bar(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str,
    x_title: str | None = None,
) -> go.Figure:
    """Churn rate (%) per category, with the overall churn rate as a reference line."""
    if df.empty:
        return empty_figure(theme)
    table = churn_rate_table(df, column)
    overall = df[config.TARGET_COLUMN].mean() * 100
    fig = go.Figure(
        go.Bar(
            x=table[column], y=table["churn_rate"], marker_color=theme["primary"],
            customdata=np.stack([table["customers"], table["churned"]], axis=-1),
            hovertemplate=(f"{column}: %{{x}}<br>Churn rate: %{{y:.1f}}%<br>"
                           "Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<extra></extra>"),
            name="Churn rate",
        )
    )
    fig.add_hline(
        y=overall, line={"color": theme["muted"], "dash": "dot", "width": 1.5},
        annotation_text=f"Overall {overall:.1f}%", annotation_font={"color": theme["muted"]},
        annotation_position="top left",
    )
    fig.update_yaxes(title_text="Churn rate (%)", rangemode="tozero")
    fig.update_xaxes(title_text=x_title or column, type="category")
    return style_figure(fig, theme, title, legend=False)


def fig_count_by_status(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str,
    barmode: str = "group", x_title: str | None = None,
) -> go.Figure:
    """Customer counts per category split by Retained / Churned."""
    if df.empty:
        return empty_figure(theme)
    data = prepare_frame(df) if "Status" not in df.columns else df
    table = data.groupby([column, "Status"], observed=True).size().reset_index(name="customers")
    table[column] = table[column].astype(str)
    fig = go.Figure()
    for status, color in status_colors(theme).items():
        part = table[table["Status"] == status]
        fig.add_bar(x=part[column], y=part["customers"], name=status, marker_color=color,
                    hovertemplate=f"{status}<br>{column}: %{{x}}<br>Customers: %{{y:,}}<extra></extra>")
    fig.update_layout(barmode=barmode)
    fig.update_xaxes(title_text=x_title or column, type="category")
    fig.update_yaxes(title_text="Customers")
    return style_figure(fig, theme, title)


def fig_histogram_by_status(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str, nbins: int = 30,
    x_title: str | None = None,
) -> go.Figure:
    """Overlaid histograms of a numeric column for retained and churned customers."""
    if df.empty:
        return empty_figure(theme)
    data = prepare_frame(df) if "Status" not in df.columns else df
    fig = go.Figure()
    for status, color in status_colors(theme).items():
        values = data.loc[data["Status"] == status, column].dropna()
        if values.empty:
            continue
        fig.add_histogram(
            x=values, name=status, nbinsx=nbins, marker_color=color, opacity=0.72,
            histnorm="percent",
            hovertemplate=f"{status}<br>{column}: %{{x}}<br>Share of group: %{{y:.1f}}%<extra></extra>",
        )
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title_text=x_title or column)
    fig.update_yaxes(title_text="% of group")
    return style_figure(fig, theme, title)


def fig_distribution(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str, nbins: int = 30
) -> go.Figure:
    """Single-series distribution (counts)."""
    if df.empty:
        return empty_figure(theme)
    fig = go.Figure(go.Histogram(x=df[column].dropna(), nbinsx=nbins, marker_color=theme["primary"],
                                 hovertemplate=f"{column}: %{{x}}<br>Customers: %{{y:,}}<extra></extra>"))
    fig.update_layout(bargap=0.05)
    fig.update_xaxes(title_text=column)
    fig.update_yaxes(title_text="Customers")
    return style_figure(fig, theme, title, legend=False)


def fig_box_by_status(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str,
) -> go.Figure:
    """Box plots of a numeric column for retained vs churned customers."""
    if df.empty:
        return empty_figure(theme)
    data = prepare_frame(df) if "Status" not in df.columns else df
    fig = go.Figure()
    for status, color in status_colors(theme).items():
        values = data.loc[data["Status"] == status, column].dropna()
        if values.empty:
            continue
        fig.add_box(y=values, name=status, marker_color=color, line={"width": 1.5},
                    boxmean=True, hovertemplate=f"{status}<br>{column}: %{{y:,.0f}}<extra></extra>")
    fig.update_yaxes(title_text=column)
    return style_figure(fig, theme, title)


def fig_share_donut(
    df: pd.DataFrame, column: str, theme: Mapping[str, str], title: str,
) -> go.Figure:
    """How churned customers are distributed across the categories of ``column``."""
    churned = df[df[config.TARGET_COLUMN] == 1]
    if churned.empty:
        return empty_figure(theme, "No churned customers in selection")
    counts = churned[column].astype(str).value_counts().sort_index()
    palette = [theme["primary"], theme["secondary"], theme["churned"], theme["muted"]]
    fig = go.Figure(
        go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.55, sort=False,
               marker={"colors": palette[: len(counts)], "line": {"color": theme["bg"], "width": 3}},
               textinfo="label+percent", textfont={"color": theme["bg"]},
               hovertemplate=f"{column}: %{{label}}<br>Churned customers: %{{value:,}} (%{{percent}})<extra></extra>")
    )
    return style_figure(fig, theme, title, legend=False)


# --------------------------------------------------------------------------- #
# Model evaluation charts
# --------------------------------------------------------------------------- #
def fig_confusion_matrix(cm: Sequence[Sequence[int]], theme: Mapping[str, str], title: str = "Confusion matrix (test set)") -> go.Figure:
    cm_arr = np.asarray(cm)
    labels = ["Stayed", "Churned"]
    total = cm_arr.sum() or 1
    text = [[f"{cm_arr[i][j]:,}<br>{cm_arr[i][j] / total:.1%}" for j in range(2)] for i in range(2)]
    fig = go.Figure(
        go.Heatmap(
            z=cm_arr, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
            text=text, texttemplate="%{text}", textfont={"size": 15, "color": "#FFFFFF"},
            colorscale=[[0, theme["panel"]], [1, theme["primary"]]], showscale=False,
            hovertemplate="%{y}, %{x}: %{z:,}<extra></extra>", xgap=3, ygap=3,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_figure(fig, theme, title, legend=False, height=360)


def _curve_traces(fig: go.Figure, theme: Mapping[str, str], series: Mapping[str, tuple[np.ndarray, np.ndarray]], kind: str) -> None:
    colors = [theme["primary"], theme["secondary"]]
    for color, (name, (y_true, proba)) in zip(colors, series.items()):
        y_true, proba = np.asarray(y_true), np.asarray(proba)
        if kind == "roc":
            x, y, _ = roc_curve(y_true, proba)
        else:
            y, x, _ = precision_recall_curve(y_true, proba)
        fig.add_scatter(x=x, y=y, mode="lines", name=name, line={"color": color, "width": 2.2},
                        hovertemplate=f"{name}<br>%{{x:.3f}}, %{{y:.3f}}<extra></extra>")


def fig_roc(series: Mapping[str, tuple[np.ndarray, np.ndarray]], theme: Mapping[str, str]) -> go.Figure:
    """ROC curves for one or more models: ``{name: (y_true, probabilities)}``."""
    fig = go.Figure()
    _curve_traces(fig, theme, series, "roc")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                    line={"color": theme["muted"], "dash": "dot", "width": 1.2})
    fig.update_xaxes(title_text="False positive rate", range=[0, 1])
    fig.update_yaxes(title_text="True positive rate (recall)", range=[0, 1.02])
    return style_figure(fig, theme, "ROC curve (test set)", height=360)


def fig_pr(series: Mapping[str, tuple[np.ndarray, np.ndarray]], theme: Mapping[str, str]) -> go.Figure:
    """Precision-recall curves for one or more models."""
    fig = go.Figure()
    _curve_traces(fig, theme, series, "pr")
    first_true = np.asarray(next(iter(series.values()))[0])
    prevalence = float(first_true.mean())
    fig.add_hline(y=prevalence, line={"color": theme["muted"], "dash": "dot", "width": 1.2},
                  annotation_text=f"Churn prevalence {prevalence:.1%}",
                  annotation_font={"color": theme["muted"]}, annotation_position="top left")
    fig.update_xaxes(title_text="Recall", range=[0, 1])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    return style_figure(fig, theme, "Precision-recall curve (test set)", height=360)


def fig_history(history: Mapping[str, Sequence[float]], metric: str, theme: Mapping[str, str], title: str) -> go.Figure:
    """Training vs validation curve for ``metric`` (e.g. ``loss`` or ``accuracy``)."""
    fig = go.Figure()
    epochs = list(range(1, len(history.get(metric, [])) + 1))
    for key, label, color, dash in (
        (metric, "Training", theme["primary"], "solid"),
        (f"val_{metric}", "Validation", theme["secondary"], "solid"),
    ):
        if key in history:
            fig.add_scatter(x=epochs, y=history[key], name=label, mode="lines",
                            line={"color": color, "width": 2.2, "dash": dash},
                            hovertemplate=f"{label}<br>Epoch %{{x}}: %{{y:.4f}}<extra></extra>")
    if "val_loss" in history:
        best = int(np.argmin(history["val_loss"])) + 1
        fig.add_vline(x=best, line={"color": theme["muted"], "dash": "dot", "width": 1.2},
                      annotation_text=f"Best epoch {best}", annotation_font={"color": theme["muted"]},
                      annotation_position="top left")
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text=metric.capitalize())
    return style_figure(fig, theme, title, height=340)


def fig_probability_distribution(y_true: np.ndarray, proba: np.ndarray, threshold: float, theme: Mapping[str, str], title: str = "Predicted churn probability (test set)") -> go.Figure:
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    fig = go.Figure()
    for value, label in STATUS_LABELS.items():
        fig.add_histogram(x=proba[y_true == value], name=label, nbinsx=40,
                          xbins={"start": 0, "end": 1, "size": 0.025},
                          marker_color=status_colors(theme)[label], opacity=0.72,
                          hovertemplate="Probability %{x:.2f}<br>Customers: %{y}<extra></extra>")
    fig.add_vline(x=threshold, line={"color": theme["text"], "dash": "dash", "width": 1.5},
                  annotation_text=f"Decision threshold {threshold:.2f}",
                  annotation_font={"color": theme["text"]}, annotation_position="top right")
    fig.update_layout(barmode="overlay", bargap=0.04)
    fig.update_xaxes(title_text="Predicted churn probability", range=[0, 1])
    fig.update_yaxes(title_text="Customers")
    return style_figure(fig, theme, title, height=340)


def fig_importance(importance: Sequence[Mapping[str, float]], theme: Mapping[str, str]) -> go.Figure:
    data = sorted(importance, key=lambda r: r["importance_mean"])
    fig = go.Figure(
        go.Bar(
            x=[r["importance_mean"] for r in data], y=[r["feature"] for r in data], orientation="h",
            error_x={"type": "data", "array": [r["importance_std"] for r in data],
                     "color": theme["muted"], "thickness": 1},
            marker_color=theme["primary"],
            hovertemplate="%{y}<br>ROC-AUC drop: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Drop in validation ROC-AUC when the feature is shuffled")
    fig.update_layout(bargap=0.3)
    return style_figure(fig, theme, "Permutation importance (validation data)", legend=False,
                        height=max(300, 30 * len(data) + 90))


def fig_metric_comparison(ann: Mapping[str, float], baseline: Mapping[str, float], theme: Mapping[str, str]) -> go.Figure:
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
               ("f1", "F1-score"), ("roc_auc", "ROC-AUC")]
    fig = go.Figure()
    for name, source, color in (("ANN", ann, theme["primary"]), ("Logistic Regression", baseline, theme["secondary"])):
        fig.add_bar(x=[label for _, label in metrics], y=[source[key] for key, _ in metrics],
                    name=name, marker_color=color,
                    hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.0], title_text="Score")
    return style_figure(fig, theme, "ANN vs Logistic Regression (test set)", height=360)


# --------------------------------------------------------------------------- #
# Prediction visuals
# --------------------------------------------------------------------------- #
def fig_risk_gauge(probability: float, threshold: float, low_upper: float, high_lower: float, theme: Mapping[str, str]) -> go.Figure:
    """Gauge of the churn probability with the three risk bands shaded."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number", value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"color": theme["text"], "size": 38}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": theme["muted"], "tickfont": {"color": theme["muted"]}},
                "bar": {"color": theme["text"], "thickness": 0.22},
                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                "steps": [
                    {"range": [0, low_upper * 100], "color": "#1F6F54"},
                    {"range": [low_upper * 100, high_lower * 100], "color": "#8A6D1E"},
                    {"range": [high_lower * 100, 100], "color": "#9B3B3B"},
                ],
                "threshold": {"line": {"color": theme["secondary"], "width": 4}, "thickness": 0.85,
                              "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=270, margin={"l": 24, "r": 24, "t": 30, "b": 0},
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": FONT_FAMILY, "color": theme["text"]})
    return fig


def fig_probability_split(churn_p: float, theme: Mapping[str, str]) -> go.Figure:
    """Single stacked bar showing retention vs churn probability."""
    fig = go.Figure()
    for label, value, color in (("Retention", 1 - churn_p, theme["retained"]), ("Churn", churn_p, theme["churned"])):
        fig.add_bar(y=[""], x=[value * 100], name=label, orientation="h", marker_color=color,
                    marker_line={"color": theme["bg"], "width": 2},
                    text=[f"{label} {value:.1%}"], textposition="inside", insidetextanchor="middle",
                    textfont={"color": theme["bg"], "size": 13},
                    hovertemplate=f"{label}: %{{x:.1f}}%<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title_text="Probability (%)")
    fig.update_yaxes(visible=False)
    return style_figure(fig, theme, height=150, legend=False)
