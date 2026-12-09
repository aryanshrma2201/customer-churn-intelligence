"""Customer Churn Intelligence - Streamlit entry point.

Run from the project root::

    streamlit run app.py

This file only wires up navigation and the persistent sidebar; all logic lives in
``src/`` and the page scripts in ``pages/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # make `import src...` work however the app is launched
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src import config, ui  # noqa: E402

st.set_page_config(
    page_title=config.UI.app_title,
    page_icon=config.UI.app_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("pages/1_Overview.py", title="Overview", icon="📊", url_path="overview", default=True),
    st.Page("pages/2_Customer_Analytics.py", title="Customer Analytics", icon="🔎", url_path="analytics"),
    st.Page("pages/3_Predict_Churn.py", title="Predict Churn", icon="🎯", url_path="predict"),
    st.Page("pages/4_Model_Performance.py", title="Model Performance", icon="📈", url_path="performance"),
]

navigation = st.navigation(PAGES, position="hidden")  # custom links are drawn in the sidebar
ui.render_sidebar(PAGES)
navigation.run()
