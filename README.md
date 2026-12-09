# 🧠 Customer Churn Intelligence

**ANN-Powered Customer Retention Analytics** - a deep-learning churn prediction system with an interactive Streamlit dashboard.

![Overview](docs/screenshots/01_overview.png)

## 1. Project overview

Customer Churn Intelligence trains an Artificial Neural Network (TensorFlow/Keras) on the public *Bank Customer Churn* dataset, compares it with a Logistic Regression baseline, and serves the saved model through a four-page dark-themed dashboard: dataset overview, exploratory analytics, single and batch churn prediction, and a model-performance report.

## 2. Problem statement

Retaining a customer is usually cheaper than acquiring a new one. Given a customer's demographics and account behaviour, the system estimates the **probability that the customer will leave**, groups customers into **risk bands**, and shows which patterns in the historical data accompany churn - so retention teams can prioritise outreach. It is a **decision-support tool**: outputs are estimates, not guarantees, and observed patterns are associations rather than causes.

## 3. Features

- Data ingestion with schema validation (missing columns, invalid targets, missing values, duplicates, out-of-range values, unexpected categories) and clear user-facing errors
- Leakage-free preprocessing pipeline (imputation, scaling, one-hot encoding, engineered features) saved and reused at inference
- Stratified train / validation / test split, fixed seeds, optional class weights, validation-tuned decision threshold
- Configurable ANN with dropout + L2, EarlyStopping, ReduceLROnPlateau and ModelCheckpoint
- Logistic Regression baseline on the identical split and preprocessing
- **Overview**: KPI cards and 7 churn breakdowns, all computed from the loaded data
- **Customer Analytics**: six filters, age / products / geography / credit-score / account charts, searchable and paginated table with CSV download
- **Predict Churn**: validated form, churn & retention probability, predicted class vs. risk band, gauge, reset button, **batch CSV prediction** with downloadable results
- **Model Performance**: metrics, classification report, confusion matrix, ROC, precision-recall, probability distribution, training curves, baseline comparison, permutation importance, plain-language explanations
- Three colour themes (Aurora, Ocean, Sunset), CSV upload for custom datasets, friendly handling of missing files/artifacts

## 4. Technology stack

Python 3.11-3.13 · TensorFlow / Keras · scikit-learn · pandas · NumPy · Plotly · Streamlit · pytest · Git/GitHub · Streamlit Community Cloud.
All charts are Plotly (interactive). Matplotlib and Seaborn are intentionally *not* dependencies because nothing in the app needs them.

## 5. Architecture

```
            ┌──────────────┐  python -m src.train   ┌───────────────────────────────┐
 CSV ─────▶ │ data_loader  │ ─▶ preprocessing ─▶ model ─▶ evaluation ─▶ artifacts/  │
            └──────────────┘        (src/train.py orchestrates)        └──────┬──────┘
                                                                               │ load (cached)
  Streamlit  app.py ─ navigation + sidebar ─ pages/1..4 ──▶ src/ui.py ─▶ prediction.py, visualization.py
```

| Module | Responsibility |
|---|---|
| `src/config.py` | paths, schema, thresholds, `TrainingConfig` |
| `src/data_loader.py` | load, validate (`ValidationReport`), clean |
| `src/preprocessing.py` | feature selection/engineering, `ColumnTransformer` pipeline, splits |
| `src/model.py` | Keras ANN, callbacks, Logistic Regression baseline |
| `src/evaluation.py` | metrics, threshold selection, overfitting summary, permutation importance |
| `src/train.py` | CLI + `run_training()` (9 logged stages) |
| `src/prediction.py` | artifact loading, input/batch validation, risk bands, inference |
| `src/visualization.py` | Plotly figures and colour themes (no Streamlit) |
| `src/ui.py` | Streamlit helpers: CSS, sidebar, cached dataset/model access |
| `app.py`, `pages/` | navigation (`st.navigation`) and the four pages |

**Data flow / artifacts.** `src.train` writes to `artifacts/`: `ann_model.keras`, `preprocessor.joblib` (the full fitted pipeline), `metadata.json` (feature names, categories, threshold, config, dataset hash, split sizes, library versions), `metrics.json` and `training_history.json`. The dashboard only **loads** these files (cache keys include file modification times, so retraining refreshes the cache); it never trains automatically.

## 6. Dataset description

`Churn_Modelling.csv` - ~10,000 bank customers. Predictors: `CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary`. Target: `Exited` (1 = churned). `RowNumber`, `CustomerId`, `Surname` and `Exited` are never model inputs. The dataset is **not included** in the repo - see [`data/README.md`](data/README.md). The default path is configurable via `CHURN_DATASET_PATH`; any compatible CSV can be uploaded in the app.

## 7. Data preprocessing

1. Validate the schema; drop duplicate rows and rows with an invalid/missing target
2. Stratified split: 20 % test (untouched) → of the rest 20 % validation → 64 / 16 / 20 overall
3. Fit the pipeline **on the training split only**: median imputation + `StandardScaler` for numeric columns, most-frequent imputation for binary flags, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for `Geography`/`Gender`
4. Stateless engineered features: `BalanceSalaryRatio`, `TenureAgeRatio`, `HasZeroBalance`
5. Class imbalance is inspected and reported; the default strategy is threshold tuning on validation data (`--class-weights` enables balanced class weights). No SMOTE is applied.

## 8. ANN architecture

`Input(n_features)` → `Dense(64, ReLU, L2)` → `Dropout(0.2)` → `Dense(32, ReLU, L2)` → `Dropout(0.2)` → `Dense(16, ReLU, L2)` → `Dropout(0.2)` → `Dense(1, sigmoid)`. Loss: binary cross-entropy; optimizer: Adam (lr 1e-3); metrics: accuracy, precision, recall, AUC. This is a starting point, not a claim of optimality; all values live in `TrainingConfig`.

## 9. Training procedure

Up to 100 epochs, batch 32, validation on the held-out validation split, EarlyStopping (patience 15, best weights restored), ReduceLROnPlateau, ModelCheckpoint, seed 42. The decision threshold is chosen by maximising F1 on **validation** data. The test set is used once, for the final report.

## 10. Evaluation metrics

Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix and classification report, plus Logistic Regression on the same split. Accuracy alone is misleading with ~20 % churners, so all are shown.

**Reference run** (real run of this code on the 10,000-row public file; seed 42; TF 2.22 / Keras 3.16; held-out test set of 2,000 customers). Numbers will differ slightly if you retrain or use other library versions - the dashboard always shows the metrics of the artifacts it loaded.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| ANN | 0.343 | 0.857 | 0.668 | 0.587 | 0.625 | 0.862 |
| Logistic Regression | 0.296 | 0.776 | 0.457 | 0.518 | 0.486 | 0.773 |

On this single split the ANN scores clearly higher than the linear baseline; a single split cannot establish statistical significance.

## 11. Installation

```bash
git clone https://github.com/<your-user>/customer-churn-intelligence.git
cd customer-churn-intelligence
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```
Tested with Python 3.13, tensorflow 2.22, keras 3.16, streamlit 1.68, pandas 3.0, numpy 2.5, scikit-learn 1.9, plotly 7.2. Python 3.11 or 3.12 is recommended if your TensorFlow wheel for 3.13 is unavailable.

## 12. Usage

```bash
# 1. Dataset: put Churn_Modelling.csv into data/   (see data/README.md)
# 2. Train (writes artifacts/)
python -m src.train                       # options: --epochs 100 --batch-size 32 --class-weights --seed 42
# 3. Launch the dashboard
streamlit run app.py
# 4. Tests
python -m pytest -q
```
Without trained artifacts the Predict and Performance pages show instructions instead of crashing. Retraining from the UI is available (explicitly, behind a confirmation) in *Model Performance → Retrain*.

## 13. Screenshots

| Customer Analytics | Predict Churn |
|---|---|
| ![](docs/screenshots/02_customer_analytics.png) | ![](docs/screenshots/03_predict_churn.png) |

| Model Performance | Curves |
|---|---|
| ![](docs/screenshots/04_model_performance.png) | ![](docs/screenshots/05_model_curves.png) |

## 14. Deployment (Streamlit Community Cloud)

1. Push the repo to GitHub (commands below). The small trained `artifacts/` (~0.2 MB) **are committed** so the deployed app can predict immediately; the dataset is not.
2. On [share.streamlit.io](https://share.streamlit.io) choose *New app*, select the repo, branch `main`, main file `app.py`.
3. In *Advanced settings* select Python 3.11 or 3.12 (matches the TensorFlow CPU wheels).
4. Deploy. The Predict and Model Performance pages work from the committed artifacts; for the Overview/Analytics pages upload a CSV in the sidebar (or add the dataset to the repo / a secure storage you control, if its licence allows).

Notes: the free tier has limited RAM (~1 GB) - `tensorflow-cpu` keeps the footprint small and the model is loaded lazily and cached. For larger models use Git LFS or external storage (e.g. a release asset or cloud bucket) and download it at start-up. Retrain locally and commit the new `artifacts/` after changing the dataset or settings.

```bash
git init && git add . && git commit -m "Customer Churn Intelligence"
git branch -M main
git remote add origin https://github.com/<your-user>/customer-churn-intelligence.git
git push -u origin main
```
*Not yet deployed - add your live app URL here after deploying.*

## 15. Limitations

- One widely used public dataset; results may not transfer to other banks, regions or time periods
- A single stratified split (no cross-validation) - metrics carry sampling uncertainty
- Probabilities are model scores, not guaranteed calibrated; risk bands and the decision threshold are adjustable business rules
- Permutation importance shows reliance, not causation; correlated features share importance
- No temporal data, so no time-series analysis and no guarantee against drift
- No fairness audit across Geography/Gender; do not use outputs for automated, high-impact decisions

## 16. Future improvements

Cross-validation and hyper-parameter search (on validation folds only), probability calibration, SHAP explanations, cost-sensitive threshold selection with user-supplied costs, drift monitoring, fairness analysis, model registry/versioning, and a REST API for batch scoring.

## License

MIT - see [LICENSE](LICENSE) (replace the placeholder name).
