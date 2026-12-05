import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Chattogram Waterlogging Prediction",
    page_icon="🌧️",
    layout="wide"
)

@st.cache_resource
def load_files():
    model = joblib.load("waterlogging_model.pkl")
    thresholds = joblib.load("risk_thresholds.pkl")
    data = pd.read_csv("chattogram_rainfall_dataset.csv")
    return model, thresholds, data

model, thresholds, data = load_files()

st.title("🌧️ Smart Waterlogging Prediction System")
st.subheader("Machine Learning Based Waterlogging Risk Estimation for Chattogram")

st.write(
    "Enter rainfall information below to estimate the waterlogging risk."
)

st.info(
    "This is an experimental rainfall-based model. "
    "It estimates risk from rainfall patterns, not verified road-level waterlogging."
)

st.header("Enter Rainfall Information")

col1, col2, col3 = st.columns(3)

with col1:
    daily_rainfall = st.number_input(
        "Daily Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=50.0
    )

with col2:
    three_day_rainfall = st.number_input(
        "3-Day Rainfall (mm)",
        min_value=0.0,
        max_value=1000.0,
        value=100.0
    )

with col3:
    month = st.selectbox(
        "Select Month",
        range(1, 13),
        index=7
    )

if st.button("Predict Waterlogging Risk"):
    input_data = pd.DataFrame([{
        "Rainfall_mm": daily_rainfall,
        "Rainfall_3day_mm": three_day_rainfall,
        "Month": month
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.header("Prediction Result")

    if prediction == "High":
        st.error("🔴 High Waterlogging Risk")
    elif prediction == "Medium":
        st.warning("🟡 Medium Waterlogging Risk")
    else:
        st.success("🟢 Low Waterlogging Risk")

    st.subheader("Model Probability")

    probability_data = pd.DataFrame({
        "Risk Level": model.classes_,
        "Probability (%)": probabilities * 100
    })

    st.bar_chart(
        probability_data.set_index("Risk Level")
    )

st.divider()

st.header("Rainfall Data Visualization")

data["Date"] = pd.to_datetime(data["Date"])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(data["Date"], data["Rainfall_mm"])
ax.set_xlabel("Date")
ax.set_ylabel("Rainfall (mm)")
ax.set_title("Daily Rainfall Trend in Chattogram")
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

st.caption(
    "Dataset: NASA POWER daily rainfall data for Chattogram. "
    "Predictions are experimental estimates."
)
