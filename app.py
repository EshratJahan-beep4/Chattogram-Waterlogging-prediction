import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium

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

st.info(
    "Experimental rainfall-based model. "
    "It estimates rainfall-related risk, not verified road-level flooding."
)

# Area information and approximate map coordinates
areas = {
    "Agrabad": [22.32374, 91.80912],
    "Muradpur": [22.3590, 91.8300],
    "Halishahar": [22.33481, 91.79232],
    "Bahaddarhat": [22.36961, 91.84215],
    "Chawkbazar": [22.35718, 91.83735],
    "GEC Circle": [22.3590, 91.8210]
}

st.header("📍 Select Chattogram Area")

selected_area = st.selectbox(
    "Choose an area",
    list(areas.keys())
)

st.write("Selected Area:", selected_area)

# Interactive map
st.subheader("🗺️ Chattogram Area Map")

city_map = folium.Map(
    location=[22.35, 91.82],
    zoom_start=12
)

for area, coordinates in areas.items():
    marker_color = (
        "blue" if area == selected_area else "gray"
    )

    folium.Marker(
        location=coordinates,
        popup=area,
        tooltip=area,
        icon=folium.Icon(color=marker_color)
    ).add_to(city_map)

st_folium(
    city_map,
    width=None,
    height=450,
    use_container_width=True
)

st.caption(
    "Map markers show approximate area locations, "
    "not measured waterlogging boundaries."
)

# Rainfall inputs
st.header("🌧️ Enter Rainfall Information")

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

    st.header("📊 Prediction Result")

    st.write("Selected Area:", selected_area)

    if prediction == "High":
        st.error("🔴 City-wide Rainfall Risk: HIGH")
    elif prediction == "Medium":
        st.warning("🟡 City-wide Rainfall Risk: MEDIUM")
    else:
        st.success("🟢 City-wide Rainfall Risk: LOW")

    st.subheader("Model Probability")

    probability_data = pd.DataFrame({
        "Risk Level": model.classes_,
        "Probability (%)": probabilities * 100
    })

    st.bar_chart(
        probability_data.set_index("Risk Level")
    )

    st.warning(
        "Area-specific ML risk is not available yet. "
        "The displayed prediction is based on city-wide rainfall "
        "and is not a separate prediction for the selected area."
    )

st.divider()

# Rainfall graph
st.header("📈 Rainfall Data Visualization")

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
    "Dataset: NASA POWER daily rainfall data for Chattogram."
)
