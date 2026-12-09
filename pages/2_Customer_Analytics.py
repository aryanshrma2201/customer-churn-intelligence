"""Page 2 - Customer Analytics: filtered exploratory analysis and data table."""
from __future__ import annotations

import math

import streamlit as st

from src import config, ui
from src import visualization as viz

theme = ui.current_theme()
ui.page_header("Customer Analytics", "Explore churn patterns across demographics and account behaviour")
df = ui.require_dataset()

# ---- Filters ---------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Filters**")
    r1 = st.columns(3)
    geographies = sorted(df["Geography"].dropna().astype(str).unique())
    genders = sorted(df["Gender"].dropna().astype(str).unique())
    products = sorted(int(p) for p in df["NumOfProducts"].dropna().unique())
    sel_geo = r1[0].multiselect("Geography", geographies, default=geographies)
    sel_gender = r1[1].multiselect("Gender", genders, default=genders)
    sel_products = r1[2].multiselect("Number of products", products, default=products)
    r2 = st.columns(3)
    age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
    sel_age = r2[0].slider("Age range", age_min, age_max, (age_min, age_max))
    sel_active = r2[1].radio("Active membership", ["All", "Active", "Inactive"], horizontal=True)
    sel_status = r2[2].radio("Churn status", ["All", "Churned", "Retained"], horizontal=True)

mask = (
    df["Geography"].astype(str).isin(sel_geo)
    & df["Gender"].astype(str).isin(sel_gender)
    & df["NumOfProducts"].isin(sel_products)
    & df["Age"].between(*sel_age)
)
if sel_active != "All":
    mask &= df["IsActiveMember"] == (1 if sel_active == "Active" else 0)
if sel_status != "All":
    mask &= df[config.TARGET_COLUMN] == (1 if sel_status == "Churned" else 0)
filtered = df[mask]

if filtered.empty:
    st.warning("No customers match these filters. Widen the filters to see charts and data.")
    st.stop()

view = viz.prepare_frame(filtered)
k = viz.kpis(view)
m1, m2, m3 = st.columns(3)
m1.metric("Customers in selection", f"{k['total']:,}", f"{k['total'] / len(df):.0%} of all customers", delta_color="off")
m2.metric("Churned", f"{k['churned']:,}")
m3.metric("Churn rate", f"{k['churn_rate']:.1f}%")
if sel_status != "All":
    st.info("A churn-status filter is active, so churn rates in the charts below are 0% or 100% by construction.")

tab_age, tab_prod, tab_geo, tab_credit, tab_acc, tab_table = st.tabs(
    ["Age", "Products", "Geography", "Credit score", "Account", "Data table"]
)

with tab_age:
    a, b = st.columns(2)
    with a:
        ui.plot(viz.fig_distribution(view, "Age", theme, "Age distribution", 30), key="an_age_dist")
    with b:
        ui.plot(viz.fig_histogram_by_status(view, "Age", theme, "Age: churned vs retained", 30), key="an_age_status")
    ui.plot(viz.fig_churn_rate_bar(view, "AgeGroup", theme, "Churn rate by age group", "Age group"), key="an_age_rate")

with tab_prod:
    a, b = st.columns(2)
    with a:
        ui.plot(viz.fig_count_by_status(view, "NumOfProducts", theme, "Customers by number of products", "stack", "Number of products"), key="an_prod_count")
    with b:
        ui.plot(viz.fig_churn_rate_bar(view, "NumOfProducts", theme, "Churn rate by number of products", "Number of products"), key="an_prod_rate")
    ui.plot(viz.fig_count_by_status(view, "NumOfProducts", theme, "Churned vs retained by number of products", "group", "Number of products"), key="an_prod_cmp")

with tab_geo:
    a, b, c = st.columns(3)
    with a:
        ui.plot(viz.fig_count_by_status(view, "Geography", theme, "Customers by geography", "stack"), key="an_geo_count")
    with b:
        ui.plot(viz.fig_churn_rate_bar(view, "Geography", theme, "Churn rate by geography"), key="an_geo_rate")
    with c:
        ui.plot(viz.fig_share_donut(view, "Geography", theme, "Where churned customers are"), key="an_geo_share")

with tab_credit:
    a, b = st.columns(2)
    with a:
        ui.plot(viz.fig_distribution(view, "CreditScore", theme, "Credit score distribution", 30), key="an_cs_dist")
    with b:
        ui.plot(viz.fig_churn_rate_bar(view, "CreditBand", theme, "Churn rate by credit score range", "Credit score range"), key="an_cs_rate")

with tab_acc:
    a, b = st.columns(2)
    with a:
        ui.plot(viz.fig_churn_rate_bar(view, "Tenure", theme, "Churn rate by tenure", "Tenure (years)"), key="an_ten")
    with b:
        ui.plot(viz.fig_box_by_status(view, "Balance", theme, "Balance: churned vs retained"), key="an_bal")
    a, b = st.columns(2)
    with a:
        ui.plot(viz.fig_box_by_status(view, "EstimatedSalary", theme, "Estimated salary: churned vs retained"), key="an_sal")
    with b:
        ui.plot(viz.fig_histogram_by_status(view, "Balance", theme, "Balance distribution (share of group)", 30), key="an_bal_hist")
    a, b = st.columns(2)
    with a:
        v = view.assign(Membership=view["IsActiveMember"].map({1: "Active", 0: "Inactive"}))
        ui.plot(viz.fig_churn_rate_bar(v, "Membership", theme, "Churn rate by active membership"), key="an_active")
    with b:
        v = view.assign(CreditCard=view["HasCrCard"].map({1: "Has card", 0: "No card"}))
        ui.plot(viz.fig_churn_rate_bar(v, "CreditCard", theme, "Churn rate by credit card ownership"), key="an_card")

with tab_table:
    ui.section("Customer data", "Surname is hidden by default; add identifier columns from the column picker if you need them.")
    default_cols = list(config.RAW_FEATURES) + [config.TARGET_COLUMN]
    all_cols = list(filtered.columns)
    t1, t2, t3 = st.columns([2, 3, 1])
    search = t1.text_input("Search CustomerId / Surname", placeholder="e.g. Hargrave or 15634602")
    chosen = t2.multiselect("Columns", all_cols, default=[c for c in default_cols if c in all_cols])
    page_size = t3.selectbox("Rows / page", list(config.UI.table_page_sizes), index=1)

    table = filtered
    if search.strip():
        needle = search.strip().lower()
        haystack = None
        for col in ("CustomerId", "Surname"):
            if col in table.columns:
                hit = table[col].astype(str).str.lower().str.contains(needle, regex=False)
                haystack = hit if haystack is None else (haystack | hit)
        if haystack is None:
            st.info("This dataset has no CustomerId or Surname column to search.")
        else:
            table = table[haystack]
    if table.empty:
        st.warning("No rows match the search.")
    elif not chosen:
        st.info("Select at least one column to display.")
    else:
        n_pages = max(1, math.ceil(len(table) / page_size))
        page = st.number_input(f"Page (1-{n_pages})", 1, n_pages, 1, step=1)
        start = (page - 1) * page_size
        st.dataframe(table[chosen].iloc[start:start + page_size], width="stretch", hide_index=True)
        st.caption(f"Showing rows {start + 1:,}-{min(start + page_size, len(table)):,} of {len(table):,}.")
        st.download_button(
            "⬇️ Download filtered data (CSV)", table[chosen].to_csv(index=False).encode("utf-8"),
            file_name="filtered_customers.csv", mime="text/csv",
        )
ui.disclaimer()
