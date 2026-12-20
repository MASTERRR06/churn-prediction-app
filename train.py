"""Train and evaluate churn models, then save the best pipeline to model.pkl.

The pipeline bundles preprocessing (scaling + categorical encoding) with the
classifier, so app.py only needs to load model.pkl — no separate scaler.
"""

import json
import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_PATH = "customer_churn_data.csv"
MODEL_PATH = "model.pkl"
METRICS_PATH = "metrics.json"

NUMERIC_FEATURES = ["Age", "Tenure", "MonthlyCharges"]
CATEGORICAL_FEATURES = ["Gender", "ContractType", "InternetService", "TechSupport"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Churn"

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "knn": KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
}


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def main():
    df = pd.read_csv(DATA_PATH)
    df["InternetService"] = df["InternetService"].fillna("Unknown")
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in MODELS.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "cv_accuracy": float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_f1": float(f1_score(y_test, y_pred)),
            "test_auc": float(roc_auc_score(y_test, y_proba)),
        }
        print(f"{name:>20}: " + ", ".join(f"{k}={v:.3f}" for k, v in results[name].items()))

    best_name = max(results, key=lambda n: results[n]["test_f1"])
    best_model = build_pipeline(MODELS[best_name])
    best_model.fit(X, y)  # refit on all data for the deployed artifact

    joblib.dump(best_model, MODEL_PATH)

    metrics = {
        "best_model": best_name,
        "features": FEATURES,
        "class_balance": {"churn": int(y.sum()), "stay": int((1 - y).sum())},
        **results,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nBest model: {best_name} -> saved to {MODEL_PATH}")
    print(f"Metrics written to {METRICS_PATH}")


if __name__ == "__main__":
    main()
