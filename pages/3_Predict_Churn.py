"""Page 3 - Predict Churn: single-customer and batch prediction with the saved ANN."""
from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src import visualization as viz
from src.data_loader import load_csv
from src.prediction import predict_batch, predict_customer
from src.utils import ChurnAppError, PredictionError, get_logger

logger = get_logger("churn.page.predict")
theme = ui.current_theme()
ui.page_header("Predict Churn", "Estimate how likely a customer is to leave, using the trained ANN")

bundle, error = ui.get_bundle()
if bundle is None:
    ui.show_missing_model_message(error)
    st.stop()

# ---- Shared settings -------------------------------------------------------------------
st.session_state.setdefault("pc_threshold", round(bundle.default_threshold, 2))
st.session_state.setdefault("pc_low", config.LOW_RISK_UPPER)
st.session_state.setdefault("pc_high", config.HIGH_RISK_LOWER)

with st.expander("⚙️ Decision threshold and risk bands", expanded=False):
    s1, s2 = st.columns(2)
    s1.slider(
        "Decision threshold (predicted class)", 0.05, 0.95, step=0.01, key="pc_threshold",
        help="A customer is predicted to churn when churn probability ≥ this value. "
             f"Default {bundle.default_threshold:.2f} was selected on validation data "
             f"({bundle.metadata.get('threshold_selection', 'n/a')}).",
    )
    low, high = s2.slider(
        "Risk bands (probability cut-offs)", 0.0, 1.0, (st.session_state["pc_low"], st.session_state["pc_high"]),
        step=0.05, help="Low < first cut-off ≤ Medium < second cut-off ≤ High",
    )
    st.session_state["pc_low"], st.session_state["pc_high"] = low, high
    st.caption(
        "The **predicted class** depends on the decision threshold; the **risk category** depends on "
        "probability bands. They answer different questions and can differ (e.g. a Medium Risk customer "
        "can still be predicted to churn). Both are adjustable business rules, not universal standards."
    )
THRESHOLD = float(st.session_state["pc_threshold"])
LOW, HIGH = float(st.session_state["pc_low"]), float(st.session_state["pc_high"])
if not LOW < HIGH:
    st.error("The risk-band cut-offs must satisfy low < high. Adjust the slider.")
    st.stop()

tab_single, tab_batch = st.tabs(["Single customer", "Batch prediction (CSV)"])

# ======================================================================================
# Single customer
# ======================================================================================
DEFAULTS = {
    "pc_credit": 650, "pc_geo": None, "pc_gender": None, "pc_age": 40, "pc_tenure": 5,
    "pc_balance": 60000.0, "pc_products": 1, "pc_card": "Yes", "pc_active": "Yes", "pc_salary": 100000.0,
}
geo_options = bundle.categories("Geography")
gender_options = bundle.categories("Gender")
DEFAULTS["pc_geo"], DEFAULTS["pc_gender"] = geo_options[0], gender_options[0]
for _key, _val in DEFAULTS.items():
    st.session_state.setdefault(_key, _val)


def reset_form() -> None:
    """Callback: restore the form defaults and clear the displayed result."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("pc_record", None)


with tab_single:
    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        credit = c1.number_input("Credit score", *config.NUMERIC_BOUNDS["CreditScore"], step=1, key="pc_credit")
        geography = c2.selectbox("Geography", geo_options, key="pc_geo")
        gender = c3.selectbox("Gender", gender_options, key="pc_gender")
        c4, c5, c6 = st.columns(3)
        age = c4.number_input("Age", *config.NUMERIC_BOUNDS["Age"], step=1, key="pc_age")
        tenure = c5.slider("Tenure (years)", 0, 10, key="pc_tenure")
        products = c6.slider("Number of products", 1, 4, key="pc_products")
        c7, c8 = st.columns(2)
        balance = c7.number_input("Account balance", 0.0, config.NUMERIC_BOUNDS["Balance"][1], step=1000.0, key="pc_balance")
        salary = c8.number_input("Estimated salary", 0.0, config.NUMERIC_BOUNDS["EstimatedSalary"][1], step=1000.0, key="pc_salary")
        c9, c10 = st.columns(2)
        has_card = c9.radio("Has credit card", ["Yes", "No"], horizontal=True, key="pc_card")
        is_active = c10.radio("Is active member", ["Yes", "No"], horizontal=True, key="pc_active")
        b1, b2, _ = st.columns([2, 1, 3])
        submitted = b1.form_submit_button("Predict Customer Churn", type="primary", width="stretch")
        b2.form_submit_button("Reset form", on_click=reset_form, width="stretch")

    if submitted:
        record = {
            "CreditScore": credit, "Geography": geography, "Gender": gender, "Age": age,
            "Tenure": tenure, "Balance": balance, "NumOfProducts": products,
            "HasCrCard": 1 if has_card == "Yes" else 0, "IsActiveMember": 1 if is_active == "Yes" else 0,
            "EstimatedSalary": salary,
        }
        st.session_state["pc_record"] = record

    record = st.session_state.get("pc_record")
    result = None
    if record is None:
        st.info("Fill in the customer details and click **Predict Customer Churn**.")
    else:
        try:
            with st.spinner("Scoring customer…"):
                result = predict_customer(bundle, record, THRESHOLD, LOW, HIGH)
        except PredictionError as exc:
            st.error(f"**Could not predict.** {exc}")

    if result is not None:
        ranges = bundle.metadata.get("training_feature_ranges", {})
        outside = [c for c, (lo, hi) in ranges.items() if c in record and not lo <= float(record[c]) <= hi]
        if outside:
            st.warning(
                "These values are outside the range seen during training (" + ", ".join(outside)
                + "), so the estimate may be less reliable."
            )

        risk_color = viz.RISK_COLORS[result.risk_category]
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            ui.kpi_card("Predicted status", result.status, f"threshold {result.decision_threshold:.2f}",
                        "#F87171" if result.predicted_churn else "#34D399")
        with r2:
            ui.kpi_card("Churn probability", f"{result.churn_probability:.1%}", "model-estimated", theme["churned"])
        with r3:
            ui.kpi_card("Retention probability", f"{result.retention_probability:.1%}", "1 − churn probability", theme["retained"])
        with r4:
            ui.kpi_card("Risk category", result.risk_category, f"bands: <{LOW:.0%} · <{HIGH:.0%} · ≥{HIGH:.0%}", risk_color)

        g, p = st.columns([1, 1])
        with g:
            ui.plot(viz.fig_risk_gauge(result.churn_probability, THRESHOLD, LOW, HIGH, theme), key="pc_gauge")
            st.caption("Gauge: shaded zones are the risk bands; the cyan marker is the decision threshold.")
        with p:
            ui.plot(viz.fig_probability_split(result.churn_probability, theme), key="pc_split")
            verdict = "above or equal to" if result.predicted_churn else "below"
            st.markdown(
                f"**How to read this:** the model estimates a **{result.churn_probability:.1%}** chance of churn. "
                f"That is {verdict} your decision threshold ({THRESHOLD:.2f}), so the predicted class is "
                f"*{result.status.lower()}*. Separately, the probability falls in the **{result.risk_category.lower()}** band."
            )
            st.caption("This is an estimate from patterns in historical data - not a certainty about this individual.")
ui.disclaimer()

# ======================================================================================
# Batch
# ======================================================================================
with tab_batch:
    st.markdown(
        "Upload a CSV with one customer per row. Required columns: "
        + ", ".join(f"`{c}`" for c in config.RAW_FEATURES)
        + ". Identifier columns are kept in the output but never used by the model; an `Exited` column is ignored."
    )
    st.download_button(
        "⬇️ Download CSV template (headers only)", ",".join(config.RAW_FEATURES) + "\n",
        file_name="batch_template.csv", mime="text/csv",
    )
    upload = st.file_uploader("Customer CSV", type=["csv"], key="batch_upload")
    if upload is not None:
        try:
            raw = load_csv(io.BytesIO(upload.getvalue()))
            with st.spinner(f"Scoring {len(raw):,} customers…"):
                scored, rejected = predict_batch(bundle, raw, THRESHOLD, LOW, HIGH)
        except ChurnAppError as exc:
            st.error(f"**Batch prediction failed.** {exc}")
        else:
            if not rejected.empty:
                st.warning(f"{len(rejected):,} of {len(raw):,} rows were skipped because of invalid values.")
                with st.expander("Show skipped rows and reasons"):
                    st.dataframe(rejected, width="stretch")
            if scored.empty:
                st.error("No valid rows to score.")
            else:
                st.success(f"Scored {len(scored):,} customers.")
                counts = scored["RiskCategory"].value_counts().reindex(config.RISK_LABELS, fill_value=0)
                fig = go.Figure(go.Bar(
                    x=list(counts.index), y=list(counts.values), marker_color=[viz.RISK_COLORS[l] for l in counts.index],
                    hovertemplate="%{x}: %{y:,} customers<extra></extra>",
                ))
                fig.update_yaxes(title_text="Customers")
                m1, m2 = st.columns([1, 2])
                with m1:
                    st.metric("Predicted to churn", f"{int(scored['PredictedChurn'].sum()):,}",
                              f"{scored['PredictedChurn'].mean():.1%} of scored", delta_color="off")
                    st.metric("Mean churn probability", f"{scored['ChurnProbability'].mean():.1%}")
                with m2:
                    ui.plot(viz.style_figure(fig, theme, "Customers by risk category", height=260, legend=False), key="pc_batch_risk")
                shown = scored.copy()
                shown[["ChurnProbability", "RetentionProbability"]] = shown[["ChurnProbability", "RetentionProbability"]].round(4)
                st.dataframe(shown.head(500), width="stretch", hide_index=True)
                if len(shown) > 500:
                    st.caption("Preview shows the first 500 rows; the download contains all rows.")
                st.download_button(
                    "⬇️ Download predictions (CSV)", shown.to_csv(index=False).encode("utf-8"),
                    file_name="churn_predictions.csv", mime="text/csv", type="primary",
                )
