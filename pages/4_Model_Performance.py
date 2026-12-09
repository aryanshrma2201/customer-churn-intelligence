"""Page 4 - Model Performance: evaluation results, baseline comparison, explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import config, ui
from src import visualization as viz
from src.config import TrainingConfig
from src.evaluation import overfitting_report
from src.utils import ChurnAppError, get_logger

logger = get_logger("churn.page.performance")
theme = ui.current_theme()
ui.page_header("Model Performance", "How well does the ANN predict churn on data it has never seen?")

bundle, error = ui.get_bundle()
metrics = ui.load_optional_json(config.METRICS_FILENAME)
history = ui.load_optional_json(config.HISTORY_FILENAME)

if bundle is None:
    ui.show_missing_model_message(error)
if bundle is not None and metrics is None:
    st.warning("`metrics.json` was not found, so evaluation results cannot be shown. Retrain with `python -m src.train`.")
if bundle is not None and history is None:
    st.warning("`training_history.json` was not found, so training curves cannot be shown.")

meta = bundle.metadata if bundle else {}
ann, base = (metrics or {}).get("ann"), (metrics or {}).get("baseline")

tab_names = ["Evaluation", "Curves", "Training", "Baseline", "Features", "Learn", "Retrain"]
t_eval, t_curves, t_train, t_base, t_feat, t_learn, t_retrain = st.tabs(tab_names)

# --------------------------------------------------------------------------- Evaluation
with t_eval:
    if ann is None:
        st.info("Evaluation metrics are unavailable until the model has been trained.")
    else:
        st.caption(f"Computed on the held-out test set ({ann['n_samples']:,} customers) at decision threshold "
                   f"{ann['threshold']:.3f} (selected on validation data, not on the test set).")
        c = st.columns(5)
        for col, (key, label) in zip(c, [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                                         ("f1", "F1-score"), ("roc_auc", "ROC-AUC")]):
            with col:
                ui.kpi_card(label, f"{ann[key]:.3f}", accent=theme["primary"])
        st.markdown("")
        left, right = st.columns([3, 2])
        with left:
            ui.section("Classification report")
            report = pd.DataFrame(ann["classification_report"]).T.rename_axis("class").reset_index()
            report = report[report["class"] != "accuracy"].round(3)
            st.dataframe(report, width="stretch", hide_index=True)
        with right:
            ui.section("Dataset split")
            sizes = meta.get("split_sizes", {})
            if sizes:
                total = sum(sizes.values())
                st.dataframe(
                    pd.DataFrame({"Split": [k.title() for k in sizes], "Customers": list(sizes.values()),
                                  "Share": [f"{v / total:.0%}" for v in sizes.values()]}),
                    width="stretch", hide_index=True)
            dist = meta.get("class_distribution")
            if dist:
                st.caption(f"Class balance: {dist['churn_rate']:.1%} churned / {1 - dist['churn_rate']:.1%} stayed.")
        with st.expander("What do these metrics mean?", expanded=True):
            st.markdown(
                "- **Accuracy**: share of all predictions that are correct. Can look high on imbalanced data even for a poor model.\n"
                "- **Precision**: of customers flagged as churners, the share that really churned (cost of false alarms).\n"
                "- **Recall**: of customers who really churned, the share we caught (cost of missed churners).\n"
                "- **F1-score**: harmonic mean of precision and recall.\n"
                "- **ROC-AUC**: probability that a random churner gets a higher score than a random stayer; independent of the threshold.\n"
                "- **Precision-recall trade-off**: lowering the threshold catches more churners (higher recall) but flags more people "
                "who would have stayed (lower precision). Choose it from the relative cost of a missed churner vs. a wasted retention offer."
            )
        half = (metrics or {}).get("ann_at_0_5")
        if half:
            st.caption(
                f"For reference, at the conventional 0.5 threshold: precision {half['precision']:.3f}, "
                f"recall {half['recall']:.3f}, F1 {half['f1']:.3f}, accuracy {half['accuracy']:.3f}."
            )

# --------------------------------------------------------------------------- Curves
with t_curves:
    preds = (metrics or {}).get("test_predictions")
    if ann is None or not preds:
        st.info("Curves are unavailable until the model has been trained and evaluated.")
    else:
        y_true = np.asarray(preds["y_true"])
        series = {"ANN": (y_true, np.asarray(preds["ann_proba"])),
                  "Logistic Regression": (y_true, np.asarray(preds["baseline_proba"]))}
        a, b = st.columns(2)
        with a:
            ui.plot(viz.fig_confusion_matrix(ann["confusion_matrix"], theme), key="mp_cm")
            st.caption("Rows are the true outcome, columns the prediction (ANN, test set).")
        with b:
            ui.plot(viz.fig_roc(series, theme), key="mp_roc")
        c, d = st.columns(2)
        with c:
            ui.plot(viz.fig_pr(series, theme), key="mp_pr")
        with d:
            ui.plot(viz.fig_probability_distribution(y_true, series["ANN"][1], ann["threshold"], theme), key="mp_dist")
        st.caption("Good separation means churners (right-shifted) and stayers (left-shifted) overlap little. "
                   "Sigmoid outputs are model-estimated probabilities and are not guaranteed to be perfectly calibrated.")

# --------------------------------------------------------------------------- Training
with t_train:
    if history is None:
        st.info("Training history is unavailable.")
    else:
        a, b = st.columns(2)
        with a:
            ui.plot(viz.fig_history(history, "accuracy", theme, "Training vs validation accuracy"), key="mp_h_acc")
        with b:
            ui.plot(viz.fig_history(history, "loss", theme, "Training vs validation loss"), key="mp_h_loss")
        gap = meta.get("overfitting_summary") or overfitting_report(history)
        if gap:
            st.markdown(
                f"Training ran for **{gap['epochs_run']}** epochs; the best validation loss was at epoch **{gap['best_epoch']}** "
                f"(train loss {gap['train_loss_at_best']:.3f}, validation loss {gap['val_loss_at_best']:.3f}, gap {gap['loss_gap_at_best']:+.3f}). "
                "Best weights were restored."
            )
            if gap["loss_gap_at_best"] > 0.05:
                st.warning("The validation loss is noticeably above the training loss - a sign of possible overfitting. "
                           "See the *Learn* tab for ways to investigate it.")
    if meta:
        left, right = st.columns(2)
        with left:
            ui.section("Training configuration")
            cfg = meta.get("training_config", {})
            st.dataframe(pd.DataFrame({"Setting": list(cfg), "Value": [str(v) for v in cfg.values()]}),
                         width="stretch", hide_index=True)
        with right:
            ui.section("Model architecture")
            st.code("\n".join(meta.get("architecture_summary", ["(not available)"])), language="text")
            versions = meta.get("library_versions", {})
            if versions:
                st.caption("Trained with " + ", ".join(f"{k} {v}" for k, v in versions.items()))

# --------------------------------------------------------------------------- Baseline
with t_base:
    if ann is None or base is None:
        st.info("Baseline results are unavailable until the model has been trained.")
    else:
        a, b = st.columns([3, 2])
        with a:
            ui.plot(viz.fig_metric_comparison(ann, base, theme), key="mp_cmp")
        with b:
            table = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC", "Threshold"],
                "ANN": [ann[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold")],
                "Logistic Regression": [base[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold")],
            }).set_index("Metric").round(3)
            st.dataframe(table, width="stretch")
        d_auc, d_f1 = ann["roc_auc"] - base["roc_auc"], ann["f1"] - base["f1"]
        if d_auc > 0.01 and d_f1 > 0.01:
            verdict = (f"On this test set the ANN scores higher than the baseline (ROC-AUC {d_auc:+.3f}, F1 {d_f1:+.3f}), "
                       "which suggests the non-linear model captures structure that a linear model misses.")
        elif d_auc < -0.01 and d_f1 < -0.01:
            verdict = (f"On this test set the baseline scores higher than the ANN (ROC-AUC {d_auc:+.3f}, F1 {d_f1:+.3f}); "
                       "the extra complexity of the ANN is not justified by these results.")
        else:
            verdict = (f"The ANN and the baseline are close (ROC-AUC {d_auc:+.3f}, F1 {d_f1:+.3f}); "
                       "these results do not show a meaningful improvement from the ANN.")
        st.info(verdict + " This is a single train/test split, so differences of a few hundredths may be within run-to-run noise.")
        st.caption("Both models use the same split, the same fitted preprocessing, and thresholds chosen on validation data.")

# --------------------------------------------------------------------------- Features
with t_feat:
    importance = (metrics or {}).get("permutation_importance")
    if not importance:
        st.info("Feature analysis is unavailable until the model has been trained.")
    else:
        ui.plot(viz.fig_importance(importance, theme), key="mp_imp")
        st.caption("Permutation importance shows which inputs the trained model relies on (larger drop = more reliance). "
                   "It reflects statistical association in the data and does **not** show that a feature causes churn. "
                   "Correlated features can share importance.")

# --------------------------------------------------------------------------- Learn
with t_learn:
    explanations = {
        "What the ANN learns": "Each hidden layer multiplies its inputs by learned weights, adds a bias and applies a ReLU. Stacking layers lets the network model non-linear effects and interactions (e.g. age combined with the number of products) that a linear model cannot express. Weights are adjusted by gradient descent to minimise binary cross-entropy.",
        "Why preprocessing is necessary": "Neural networks are sensitive to feature scale, so numeric inputs are standardised; categories such as Geography are one-hot encoded because a network cannot interpret text. Missing values are imputed. All statistics are learned from the training split only and reused unchanged at prediction time, otherwise information from the test data would leak into training.",
        "How the sigmoid output is interpreted": "The final neuron applies a sigmoid, squashing its output into (0, 1). We read it as the model's estimated probability of churn. It is a score trained to be probability-like, not a guaranteed calibrated probability: a score of 0.7 does not promise that 70% of such customers will churn.",
        "Why threshold selection matters": "Turning a probability into a yes/no prediction needs a cut-off. A low threshold flags more customers (more churners caught, more false alarms); a high threshold flags fewer (fewer false alarms, more missed churners). Here the threshold is chosen on validation data to maximise F1 and can be changed on the prediction page to match business costs.",
        "How overfitting can occur": "A network with enough capacity can memorise training noise: training loss keeps falling while validation loss rises. This project uses dropout, L2 regularisation, early stopping and learning-rate reduction to limit it. To investigate: compare train and validation curves, shrink the network, raise dropout/L2, collect more data, or use cross-validation.",
        "Why accuracy may be misleading on imbalanced data": "If only ~20% of customers churn, a model that always predicts 'stays' is ~80% accurate yet catches no churner. Precision, recall, F1, ROC-AUC and the confusion matrix reveal how well the minority class is actually identified.",
    }
    for title, text in explanations.items():
        with st.expander(title, expanded=False):
            st.write(text)
    ui.disclaimer()

# --------------------------------------------------------------------------- Retrain
with t_retrain:
    st.markdown("Training is **never** run automatically. Use this only when you want to rebuild the artifacts "
                "from the active dataset (default file or uploaded CSV). On resource-limited hosts, prefer training locally "
                f"with `{ui.TRAIN_COMMAND}` and committing the artifacts.")
    r1, r2, r3 = st.columns(3)
    epochs = r1.number_input("Max epochs", 5, 300, TrainingConfig().epochs, step=5)
    batch = r2.selectbox("Batch size", [16, 32, 64, 128], index=1)
    lr = r3.selectbox("Learning rate", [0.0003, 0.001, 0.003], index=1)
    confirm = st.checkbox("I understand this overwrites the saved model artifacts.")
    if st.button("Retrain model", disabled=not confirm, type="primary"):
        state = ui.get_dataset()
        if state.df is None:
            st.error(f"Cannot train: {state.error}")
        else:
            from src.train import run_training  # imported lazily so the page loads fast

            log: list[str] = []
            placeholder = st.empty()

            def echo(message: str) -> None:
                log.append(message)
                placeholder.code("\n".join(log), language="text")

            try:
                with st.spinner("Training… this can take a minute or two."):
                    run_training(
                        state.df, config.ARTIFACTS_DIR,
                        TrainingConfig(epochs=int(epochs), batch_size=int(batch), learning_rate=float(lr)),
                        dataset_info={"path": state.source, "rows_raw": int(state.report.n_rows)},
                        echo=echo,
                    )
            except ChurnAppError as exc:
                st.error(f"Training failed: {exc}")
            except Exception:  # noqa: BLE001
                logger.exception("Unexpected training failure")
                st.error("Training failed unexpectedly. Check the application logs for details.")
            else:
                st.success("Training complete. Reloading the new artifacts…")
                st.rerun()
