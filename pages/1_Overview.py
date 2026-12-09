"""Page 1 - Overview dashboard: KPIs and churn breakdowns."""
from __future__ import annotations

import streamlit as st

from src import config, ui
from src import visualization as viz

theme = ui.current_theme()
ui.page_header("Overview", "A summary of customer churn in the loaded dataset")
df = ui.require_dataset()
state = ui.get_dataset()

# ---- Filters ---------------------------------------------------------------------
f1, f2, f3 = st.columns([2, 2, 3])
geographies = sorted(df["Geography"].dropna().astype(str).unique())
genders = sorted(df["Gender"].dropna().astype(str).unique())
sel_geo = f1.multiselect("Geography", geographies, default=geographies)
sel_gender = f2.multiselect("Gender", genders, default=genders)
f3.caption("Filters apply to every KPI and chart on this page.")

view = df[df["Geography"].astype(str).isin(sel_geo) & df["Gender"].astype(str).isin(sel_gender)]
if view.empty:
    st.warning("No customers match the selected filters. Select at least one geography and gender.")
    st.stop()
view = viz.prepare_frame(view)

# ---- KPIs --------------------------------------------------------------------------
k = viz.kpis(view)
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.kpi_card("Total customers", f"{k['total']:,}", "valid customer records", theme["primary"])
with c2:
    ui.kpi_card("Churned customers", f"{k['churned']:,}", "Exited = 1", theme["churned"])
with c3:
    ui.kpi_card("Churn rate", f"{k['churn_rate']:.1f}%", "churned ÷ total", "#F87171")
with c4:
    ui.kpi_card("Retention rate", f"{k['retention_rate']:.1f}%", f"{k['stayed']:,} stayed", theme["retained"])

# ---- Charts ------------------------------------------------------------------------
ui.section("Where does churn happen?", "Churn rate = churned customers ÷ customers in each group. The dotted line is the overall rate.")
a, b = st.columns([1, 2])
with a:
    ui.plot(viz.fig_churn_donut(view, theme), key="ov_donut")
with b:
    ui.plot(viz.fig_churn_rate_bar(view, "Geography", theme, "Churn rate by geography"), key="ov_geo")

c, d = st.columns(2)
with c:
    ui.plot(viz.fig_churn_rate_bar(view, "Gender", theme, "Churn rate by gender"), key="ov_gender")
with d:
    ui.plot(viz.fig_churn_rate_bar(view, "AgeGroup", theme, "Churn rate by age group", "Age group"), key="ov_age")

e, f = st.columns(2)
with e:
    ui.plot(viz.fig_churn_rate_bar(view, "NumOfProducts", theme, "Churn rate by number of products", "Number of products"), key="ov_products")
with f:
    view_active = view.assign(Membership=view["IsActiveMember"].map({1: "Active", 0: "Inactive"}))
    ui.plot(viz.fig_churn_rate_bar(view_active, "Membership", theme, "Churn rate by active membership"), key="ov_active")

ui.plot(viz.fig_churn_rate_bar(view, "Tenure", theme, "Churn rate by tenure", "Tenure (years)"), key="ov_tenure")
st.caption(
    "Small groups can produce volatile rates - hover a bar to see how many customers it contains. "
    "Differences between groups are associations and do not prove a cause."
)

# ---- Dataset summary (date-independent) --------------------------------------------------
ui.section("Dataset summary", "No date column is present, so no time trends are shown.")
with st.expander("Data quality and descriptive statistics", expanded=False):
    rep = state.report
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows (raw file)", f"{rep.n_rows:,}")
    q2.metric("Columns", rep.n_columns)
    q3.metric("Duplicate rows", rep.duplicate_rows)
    q4.metric("Missing values", sum(rep.missing_values.values()))
    for warning in state.warnings:
        st.warning(warning)
    st.dataframe(
        view[[c for c in config.NUMERIC_FEATURES]].describe().T.round(2),
        width="stretch",
    )
    st.caption(
        f"Identifier columns ({', '.join(config.IDENTIFIER_COLUMNS)}) are never used as model features, "
        f"and '{config.TARGET_COLUMN}' is the target."
    )
ui.disclaimer()
