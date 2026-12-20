# Customer Churn Prediction

A machine learning project that predicts whether a customer is likely to churn,
with a Streamlit web app for interactive predictions.

![App input form](app-screenshot.png)

![Prediction result](app-screenshot-result.png)

## Features used

| Feature | Type |
|---|---|
| Age | numeric |
| Gender | categorical |
| Tenure | numeric (months) |
| MonthlyCharges | numeric ($) |
| ContractType | categorical |
| InternetService | categorical |
| TechSupport | categorical |

`CustomerID` and `TotalCharges` are excluded (`TotalCharges` ≈ `MonthlyCharges × Tenure`, so it adds no information).

## Project structure

```
customer_churn_data.csv   dataset (1000 rows, synthetic)
notebook.ipynb            exploratory analysis + initial model comparison
train.py                  trains/evaluates models, saves best pipeline -> model.pkl, metrics.json
model.pkl                 trained sklearn Pipeline (preprocessing + classifier)
metrics.json              held-out test metrics for each model
app.py                    Streamlit prediction app
requirements.txt          Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retraining

```bash
python train.py
```

This compares Logistic Regression, KNN, and Random Forest with 5-fold stratified CV
plus a held-out test split, picks the best model by F1 score, refits it on all data,
and writes `model.pkl` + `metrics.json`.

## Results (held-out test set)

See `metrics.json` for the latest numbers. On this dataset Random Forest performs
best, but note:

- **The data is synthetic** and small (1000 rows).
- **The class balance is skewed** (~88% churn / ~12% stay), and some feature
  combinations are deterministic (e.g., Month-to-Month contracts always churn),
  so near-perfect scores are expected and do not generalize to real customers.
- Probabilities shown in the app are model estimates, not calibrated guarantees.
