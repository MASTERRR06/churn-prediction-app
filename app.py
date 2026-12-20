"""Customer churn prediction Streamlit app.

Loads model.pkl, a scikit-learn Pipeline that includes preprocessing
(scaling + categorical encoding) and the classifier. Feature names and
order must match train.py -> FEATURES.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["Age", "Gender", "Tenure", "MonthlyCharges", "ContractType", "InternetService", "TechSupport"]


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()


def load_metrics() -> dict:
    path = Path("metrics.json")
    return json.loads(path.read_text()) if path.exists() else {}


def predict(inputs: dict) -> float:
    """Return P(churn) for a single customer profile."""
    row = pd.DataFrame([inputs], columns=FEATURES)
    return float(model.predict_proba(row)[0][1])


def risk_level(p: float) -> tuple[str, str]:
    if p >= 0.6:
        return "High Risk", "error"
    if p >= 0.4:
        return "Medium Risk", "warning"
    return "Low Risk", "success"


st.set_page_config(page_title="Customer Churn Predictor", page_icon="🎯", layout="centered")

st.title("🎯 Customer Churn Predictor")
st.caption("Estimate whether a customer is likely to leave based on their profile.")

with st.form("customer_form", border=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", min_value=18, max_value=90, value=40)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

    with col2:
        monthly_charge = st.slider("Monthly Charge ($)", min_value=10.0, max_value=150.0, value=70.0, step=1.0)
        contract = st.selectbox("Contract type", ["Month-to-Month", "One-Year", "Two-Year"])

    with col3:
        internet = st.selectbox("Internet service", ["DSL", "Fiber Optic"])
        support = st.radio("Tech support", ["Yes", "No"], horizontal=True)

    submitted = st.form_submit_button("🔮 Predict Churn", type="primary", use_container_width=True)

if submitted:
    inputs = {
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charge,
        "ContractType": contract,
        "InternetService": internet,
        "TechSupport": support,
    }
    churn_probability = predict(inputs)
    level, tone = risk_level(churn_probability)

    if tone == "error":
        st.error(f"### ⚠️ {level}")
    elif tone == "warning":
        st.warning(f"### 🟠 {level}")
    else:
        st.success(f"### ✅ {level}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{churn_probability:.1%}")
    m2.metric("Likelihood to stay", f"{1 - churn_probability:.1%}")
    m3.metric("Risk level", level)

    st.progress(churn_probability)

    if churn_probability >= 0.6:
        st.write("**Recommendation:** This customer is likely to churn — consider proactive retention outreach.")
    elif churn_probability >= 0.4:
        st.write("**Recommendation:** Moderate risk — monitor usage and engagement closely.")
    else:
        st.write("**Recommendation:** Customer appears satisfied — keep the current experience.")

    st.caption(
        "This is a model estimate, not a guarantee. Probabilities come from a "
        "RandomForest trained on a small synthetic dataset — treat them as directional only."
    )

    metrics = load_metrics()
    if metrics:
        with st.expander("📊 Model performance (held-out test set)"):
            best = metrics.get("best_model", "?")
            scores = metrics.get(best, {})
            st.write(f"**Model:** {best.replace('_', ' ').title()}")
            st.write(f"- Accuracy: **{scores.get('test_accuracy', 0):.1%}**")
            st.write(f"- F1 score: **{scores.get('test_f1', 0):.1%}**")
            st.write(f"- ROC-AUC: **{scores.get('test_auc', 0):.3f}**")
            balance = metrics.get("class_balance", {})
            st.caption(
                f"Training data is imbalanced: {balance.get('churn', '?')} churn vs "
                f"{balance.get('stay', '?')} stay — interpret scores accordingly."
            )

    with st.expander("📝 View input summary"):
        st.dataframe(pd.DataFrame(inputs.items(), columns=["Feature", "Value"]), hide_index=True, use_container_width=True)
else:
    st.info("👆 Fill in the customer details above and click **Predict Churn** to see results.")
