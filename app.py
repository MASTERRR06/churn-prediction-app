#Gender -> 1 Female , 0 Male
#Churn -> 1 yes , 0 No
#Scaler is imported as Scaler.pkl
#Model is imported as Model.pkl
#Order of X->'Age', 'Gender', 'Tenure', 'MonthlyCharges '

import streamlit as st 
import joblib
import numpy as np

# Load models
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

# App title and description
st.title("🎯 Customer Churn Prediction")
st.write("Predict whether a customer is likely to churn based on their profile.")
st.divider()

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=10, max_value=100, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=130, value=10)
    monthlycharge = st.number_input("Monthly Charge ($)", min_value=30, max_value=150, value=50)

st.divider()

# Predict button
if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
    # Prepare input
    gender_selected = 1 if gender == "Female" else 0
    x = [age, gender_selected, tenure, monthlycharge]
    X1 = np.array(x)
    x_array = scaler.transform([X1])
    
    # Make prediction
    prediction = model.predict(x_array)[0]
    prediction_proba = model.predict_proba(x_array)[0]
    
    st.divider()
    
    # Display result with color coding
    if prediction == 1:
        st.error("### ⚠️ High Churn Risk")
        st.write(f"**Prediction:** Customer is likely to churn")
        st.write(f"**Confidence:** {prediction_proba[1]:.1%}")
        st.write("💡 **Recommendation:** Consider retention strategies for this customer")
    else:
        st.success("### ✅ Low Churn Risk")
        st.write(f"**Prediction:** Customer is likely to stay")
        st.write(f"**Confidence:** {prediction_proba[0]:.1%}")
        st.write("💡 **Recommendation:** Customer appears satisfied")
    
    st.balloons()
    
    # Show input summary
    with st.expander("📊 View Input Summary"):
        st.write(f"- **Age:** {age} years")
        st.write(f"- **Gender:** {gender}")
        st.write(f"- **Tenure:** {tenure} months")
        st.write(f"- **Monthly Charge:** ${monthlycharge}")
else:
    st.info("👆 Enter customer details above and click 'Predict Churn' to see results")