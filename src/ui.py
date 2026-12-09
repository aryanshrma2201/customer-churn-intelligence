"""Streamlit UI helpers: theming, sidebar, cached data/model access, small components.

This is the only module (besides ``app.py`` and ``pages/``) that imports Streamlit.
All ML logic stays in the other ``src`` modules.
"""
from __future__ import annotations

import html
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from . import config
from .data_loader import ValidationReport, clean_dataset, load_csv, validate_dataframe
from .prediction import ModelBundle, load_bundle, missing_artifacts
from .utils import (
    ChurnAppError,
    MissingArtifactsError,
    ModelLoadError,
    artifacts_token,
    get_logger,
    load_json,
)
from .visualization import DEFAULT_THEME, THEMES, get_theme

logger = get_logger("churn.ui")

TRAIN_COMMAND = "python -m src.train"
UPLOAD_KEY = "dataset_uploader"


# --------------------------------------------------------------------------- #
# Theme + CSS
# --------------------------------------------------------------------------- #
def current_theme() -> dict[str, str]:
    """The colour theme selected in the sidebar."""
    return get_theme(st.session_state.get("theme_name", DEFAULT_THEME))


def inject_css(theme: dict[str, str]) -> None:
    """Inject the dashboard stylesheet for the selected colour theme."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    :root {{
        --bg: {theme['bg']}; --panel: {theme['panel']}; --border: {theme['border']};
        --text: {theme['text']}; --muted: {theme['muted']};
        --primary: {theme['primary']}; --secondary: {theme['secondary']};
    }}
    html, body, [class*="css"], .stApp {{ font-family: Inter, 'Segoe UI', system-ui, sans-serif; }}
    .stApp {{
        background:
          radial-gradient(1100px 520px at 12% -8%, color-mix(in srgb, var(--primary) 22%, transparent), transparent 60%),
          radial-gradient(900px 480px at 100% 0%, color-mix(in srgb, var(--secondary) 14%, transparent), transparent 55%),
          var(--bg);
        color: var(--text);
    }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }}
    [data-testid="stSidebar"] {{ background: var(--panel); border-right: 1px solid var(--border); }}
    [data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
    h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.01em; }}
    p, li, label, .stMarkdown {{ color: var(--text); }}
    [data-testid="stCaptionContainer"], small {{ color: var(--muted) !important; }}

    .brand {{ display:flex; align-items:center; gap:.65rem; margin-bottom:.4rem; }}
    .brand-logo {{ font-size:1.7rem; width:2.6rem; height:2.6rem; display:grid; place-items:center;
        border-radius:.9rem; background: linear-gradient(135deg, var(--primary), var(--secondary)); }}
    .brand-title {{ font-weight:700; font-size:1.02rem; line-height:1.15; }}
    .brand-sub {{ color:var(--muted); font-size:.74rem; }}

    .page-hero {{ margin: 0 0 1.4rem 0; }}
    .page-hero h1 {{ font-size:2.05rem; font-weight:700; margin:0 0 .2rem 0;
        background: linear-gradient(90deg, var(--text) 30%, var(--secondary)); -webkit-background-clip:text;
        background-clip:text; color:transparent; }}
    .page-hero p {{ color: var(--muted); margin:0; font-size:1rem; }}

    .kpi-card {{ background: var(--panel); border:1px solid var(--border); border-radius:18px;
        padding:1.05rem 1.2rem; position:relative; overflow:hidden; height:100%; }}
    .kpi-card::before {{ content:''; position:absolute; left:0; top:0; bottom:0; width:4px;
        background: var(--accent, var(--primary)); }}
    .kpi-label {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.07em; font-weight:600; }}
    .kpi-value {{ font-size:1.95rem; font-weight:700; line-height:1.2; margin-top:.15rem; color:var(--text); }}
    .kpi-sub {{ color:var(--muted); font-size:.8rem; margin-top:.1rem; }}

    .section-title {{ font-size:1.12rem; font-weight:650; margin:1.6rem 0 .15rem 0; }}
    .section-sub {{ color:var(--muted); font-size:.88rem; margin-bottom:.6rem; }}

    .panel {{ background: var(--panel); border:1px solid var(--border); border-radius:18px; padding:1rem 1.2rem; }}
    .risk-pill {{ display:inline-block; padding:.2rem .75rem; border-radius:999px; font-weight:650; font-size:.85rem; }}
    .status-dot {{ display:inline-block; width:.6rem; height:.6rem; border-radius:50%; margin-right:.45rem; }}
    .status-row {{ font-size:.85rem; color:var(--text); margin:.15rem 0; }}
    .status-row span.muted {{ color:var(--muted); }}
    .disclaimer {{ border:1px solid var(--border); border-left:4px solid var(--secondary); background: var(--panel);
        border-radius:12px; padding:.7rem 1rem; color:var(--muted); font-size:.86rem; }}

    [data-testid="stPlotlyChart"] {{ background: var(--panel); border:1px solid var(--border);
        border-radius:18px; padding:.4rem .5rem; overflow:hidden; }}
    [data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:14px; overflow:hidden; }}
    [data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:14px; background: var(--panel); }}
    [data-testid="stForm"] {{ border:1px solid var(--border); border-radius:18px; background: var(--panel); }}

    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"],
    .stDownloadButton > button[kind="primary"] {{
        background: linear-gradient(90deg, var(--primary), color-mix(in srgb, var(--primary) 55%, var(--secondary)));
        border:0; color:#fff; border-radius:12px; font-weight:600; }}
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius:12px; }}
    [data-baseweb="tab-highlight"] {{ background-color: var(--secondary) !important; }}
    [data-baseweb="tab-list"] {{ gap:.4rem; }}
    a {{ color: var(--secondary); }}
    [data-testid="stSidebarNav"] {{ display:none; }}
    @media (max-width: 640px) {{ .page-hero h1 {{ font-size:1.6rem; }} .kpi-value {{ font-size:1.6rem; }} }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Dataset access (cached)
# --------------------------------------------------------------------------- #
@dataclass
class DatasetState:
    """What the UI knows about the active dataset."""

    df: pd.DataFrame | None = None
    report: ValidationReport | None = None
    source: str = ""
    error: str | None = None
    uploaded: bool = False
    warnings: list[str] = field(default_factory=list)


def _build_state(raw: pd.DataFrame, source: str, uploaded: bool) -> DatasetState:
    report = validate_dataframe(raw, require_target=True)
    if not report.is_valid:
        return DatasetState(report=report, source=source, uploaded=uploaded,
                            error="; ".join(report.errors))
    return DatasetState(df=clean_dataset(raw), report=report, source=source,
                        uploaded=uploaded, warnings=report.warnings)


@st.cache_data(show_spinner="Loading dataset…")
def _load_default(path: str, mtime_ns: int) -> DatasetState:  # noqa: ARG001 - mtime busts cache
    try:
        return _build_state(load_csv(Path(path)), Path(path).name, uploaded=False)
    except ChurnAppError as exc:
        return DatasetState(error=str(exc), source=Path(path).name)


@st.cache_data(show_spinner="Validating uploaded dataset…")
def _load_uploaded(content: bytes, name: str) -> DatasetState:
    try:
        return _build_state(load_csv(io.BytesIO(content)), name, uploaded=True)
    except ChurnAppError as exc:
        return DatasetState(error=str(exc), source=name, uploaded=True)
    except Exception as exc:  # noqa: BLE001 - never show a raw traceback to the user
        logger.exception("Unexpected error while reading the uploaded dataset")
        return DatasetState(error="The uploaded file could not be read as a CSV.",
                            source=name, uploaded=True)


def get_dataset() -> DatasetState:
    """Active dataset: the uploaded CSV if present, otherwise the default path."""
    uploaded = st.session_state.get(UPLOAD_KEY)
    if uploaded is not None:
        return _load_uploaded(uploaded.getvalue(), uploaded.name)
    path = config.DEFAULT_DATASET_PATH
    mtime = path.stat().st_mtime_ns if path.is_file() else 0
    return _load_default(str(path), mtime)


def require_dataset() -> pd.DataFrame:
    """Return the cleaned dataset or show a helpful message and stop the page."""
    state = get_dataset()
    if state.df is None:
        st.error(f"**Dataset unavailable.** {state.error}")
        st.info(
            "Upload a compatible CSV (columns: " + ", ".join(config.REQUIRED_COLUMNS_TRAINING)
            + ") in the sidebar, or place `Churn_Modelling.csv` in the `data/` folder. "
            "See `data/README.md` for details."
        )
        st.stop()
    return state.df


# --------------------------------------------------------------------------- #
# Model access (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model…")
def _load_bundle_cached(directory: str, token: str) -> ModelBundle:  # noqa: ARG001
    return load_bundle(Path(directory))


@st.cache_data(show_spinner=False)
def _load_json_cached(path: str, token: str) -> Any:  # noqa: ARG001
    return load_json(Path(path))


def get_bundle() -> tuple[ModelBundle | None, str | None]:
    """Load saved artifacts. Returns ``(bundle, error_message)``."""
    directory = config.ARTIFACTS_DIR
    missing = missing_artifacts(directory)
    if missing:
        return None, MissingArtifactsError(missing, directory).args[0]
    token = artifacts_token(directory, config.REQUIRED_ARTIFACTS)
    try:
        return _load_bundle_cached(str(directory), token), None
    except ModelLoadError as exc:
        return None, str(exc)


def load_optional_json(name: str) -> Any | None:
    """Load ``metrics.json`` / ``training_history.json`` if present, else ``None``."""
    path = config.ARTIFACTS_DIR / name
    if not path.is_file():
        return None
    token = artifacts_token(config.ARTIFACTS_DIR, (name,))
    try:
        return _load_json_cached(str(path), token)
    except (OSError, ValueError):
        logger.exception("Could not read %s", path)
        return None


def show_missing_model_message(error: str | None) -> None:
    """Explain how to create the artifacts when the model cannot be loaded."""
    st.error(f"**Model not available.** {error or ''}")
    st.info(
        "Train the model once from the project root, then refresh this page:\n\n"
        f"```bash\n{TRAIN_COMMAND}\n```\n"
        "Training needs the dataset in `data/Churn_Modelling.csv` (see `data/README.md`). "
        "Alternatively, copy previously trained artifacts into the `artifacts/` folder."
    )


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str | None = None) -> None:
    style = f' style="--accent:{accent}"' if accent else ""
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card"{style}><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def disclaimer() -> None:
    st.markdown(
        '<div class="disclaimer"><b>Decision-support only.</b> Predictions are model-based estimates, '
        "not guarantees, and the probabilities are not guaranteed to be perfectly calibrated. "
        "Observed patterns are associations, not proof of cause. Review retention decisions in "
        "their business context.</div>",
        unsafe_allow_html=True,
    )


def plot(fig, key: str | None = None) -> None:
    """Render a Plotly figure with the shared settings."""
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def status_line(color: str, label: str, value: str) -> None:
    st.markdown(
        f'<div class="status-row"><span class="status-dot" style="background:{color}"></span>'
        f'<b>{html.escape(label)}</b> <span class="muted">{html.escape(value)}</span></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(pages: list) -> None:
    """Persistent sidebar: brand, navigation, theme, dataset and model status."""
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="brand-logo">{config.UI.app_icon}</div><div>'
            f'<div class="brand-title">{config.UI.app_title}</div>'
            f'<div class="brand-sub">{config.UI.app_subtitle}</div></div></div>',
            unsafe_allow_html=True,
        )
        st.divider()
        for page in pages:
            st.page_link(page)
        st.divider()

        st.selectbox("🎨 Color theme", list(THEMES), key="theme_name")
        inject_css(current_theme())  # inject early so the first paint is already styled

        with st.expander("📁 Dataset", expanded=False):
            st.file_uploader(
                "Upload a churn CSV", type=["csv"], key=UPLOAD_KEY,
                help="Must contain: " + ", ".join(config.REQUIRED_COLUMNS_TRAINING),
            )
            st.caption("Without an upload, the default dataset path is used.")

        state = get_dataset()
        st.markdown("**Status**")
        if state.df is not None:
            origin = "uploaded" if state.uploaded else "default"
            status_line("#34D399", "Dataset", f"{len(state.df):,} rows · {origin}")
            st.caption(state.source)
        else:
            status_line("#F87171", "Dataset", "unavailable")
            if state.error:
                st.caption(state.error)

        # Status is read from the small metadata file; the model itself is loaded lazily
        # (only on pages that need it) so the first page paint is not blocked by TensorFlow.
        missing = missing_artifacts(config.ARTIFACTS_DIR)
        meta = None if missing else load_optional_json(config.METADATA_FILENAME)
        if not missing and meta is not None:
            trained = str(meta.get("trained_at_utc", ""))[:10]
            status_line("#34D399", "Model", f"ready · trained {trained}")
        elif not missing:
            status_line("#FBBF24", "Model", "artifacts present, metadata unreadable")
        else:
            status_line("#F87171", "Model", "not available")
            st.caption("Run `python -m src.train`")
