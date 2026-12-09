# Dataset setup

This project uses the public **Bank Customer Churn** dataset, usually distributed as
`Churn_Modelling.csv` (about 10,000 rows). The data file is **not** committed to the
repository (see `.gitignore`); you must provide it yourself.

## Where to get it
Search for "Churn Modelling" / "Churn_Modelling.csv" on Kaggle or GitHub and check the
licence of the copy you choose. The development run for this project used a public
GitHub mirror of the file (10,000 rows, 14 columns, 20.4% churn).

## Required columns
`RowNumber, CustomerId, Surname, CreditScore, Geography, Gender, Age, Tenure, Balance,
NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited`

- `Exited` is the target (0 = stayed, 1 = churned) and is never used as a feature.
- `RowNumber`, `CustomerId` and `Surname` are identifiers and are never used as features.
  (Only the ten predictor columns are required for prediction; training also needs `Exited`.)

## Using it
1. **Local training / default dataset:** save the file as `data/Churn_Modelling.csv`
   (or point `CHURN_DATASET_PATH` at another location), then run `python -m src.train`.
2. **Dashboard upload:** open the sidebar -> *Dataset* and upload any compatible CSV.
   The upload is held in memory for your session only.

Do not commit confidential customer data.
