import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import folium
import requests
from streamlit_folium import st_folium
from datetime import datetime

st.set_page_config(
    page_title="Chattogram Waterlogging Prediction",
    page_icon="🌧️",
    layout="wide"
)

# Load the existing ML model and dataset
@st.cache_resource
def load_files():
    model = joblib.load("waterlogging_model.pkl")
    thresholds = joblib.load("risk_thresholds.pkl")
    data = pd.read_csv("chattogram_rainfall_dataset.csv")
    return model, thresholds, data

model, thresholds, data = load_files()

st.title("🌧️ Smart Waterlogging Prediction System")
st.subheader(
    "Machine Learning Based Waterlogging Risk Estimation for Chattogram"
)

st.info(
    "This is an experimental rainfall-based model. "
    "It estimates city-wide rainfall risk, not verified "
    "area-specific road flooding."
)

# Initialize session state
defaults = {
    "latitude": None,
    "longitude": None,
    "place_name": "",
    "weather_loaded": False,
    "prediction": None,
    "probabilities": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -----------------------------------
# LOCATION SEARCH AND WEATHER
# -----------------------------------

st.header("📍 Search Your Location")

location_query = st.text_input(
    "Enter an area in Chattogram",
    placeholder="Example: Agrabad, Chattogram"
)

if st.button("🔍 Search Location & Get Weather"):

    if not location_query.strip():
        st.warning("Please enter a location name.")

    else:
        try:
            # Find location coordinates
            geo_url = "https://geocoding-api.open-meteo.com/v1/search"

            geo_params = {
                "name": location_query,
                "count": 10,
                "language": "en",
                "format": "json"
            }

            geo_response = requests.get(
                geo_url,
                params=geo_params,
                timeout=20
            )
            geo_response.raise_for_status()

            geo_data = geo_response.json()
            results = geo_data.get("results", [])

            # Keep Bangladesh results
            bangladesh_results = [
                item for item in results
                if item.get("country_code") == "BD"
            ]

            # Prefer results in Chattogram/Chittagong
            chattogram_results = [
                item for item in bangladesh_results
                if any(
                    word in str(item.get("admin1", "")).lower()
                    for word in ["chattogram", "chittagong"]
                )
            ]

            if chattogram_results:
                selected_location = chattogram_results[0]

            elif bangladesh_results:
                selected_location = bangladesh_results[0]
                st.warning(
                    "The result could not be confirmed as being "
                    "inside Chattogram. Please check the location."
                )

            else:
                selected_location = None

            if selected_location is None:
                st.error(
                    "Location not found in Bangladesh. "
                    "Try writing the area name with Chattogram."
                )

            else:
                latitude = selected_location["latitude"]
                longitude = selected_location["longitude"]

                place_name = selected_location["name"]
                admin_name = selected_location.get("admin1", "")
                country_name = selected_location.get("country", "")

                # Get current and recent weather
                weather_url = "https://api.open-meteo.com/v1/forecast"

                weather_params = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": (
                        "temperature_2m,"
                        "relative_humidity_2m,"
                        "precipitation,"
                        "wind_speed_10m"
                    ),
                    "daily": "precipitation_sum",
                    "past_days": 3,
                    "forecast_days": 1,
                    "timezone": "Asia/Dhaka"
                }

                weather_response = requests.get(
                    weather_url,
                    params=weather_params,
                    timeout=20
                )
                weather_response.raise_for_status()

                weather_data = weather_response.json()

                current_weather = weather_data["current"]
                daily_weather = weather_data["daily"]

                daily_rain_values = daily_weather.get(
                    "precipitation_sum", []
                )

                # Use the most recent completed day's rainfall
                if len(daily_rain_values) >= 2:
                    daily_rainfall = daily_rain_values[-2] or 0
                else:
                    daily_rainfall = current_weather.get(
                        "precipitation", 0
                    ) or 0

                # Sum the last three completed days
                if len(daily_rain_values) >= 4:
                    three_day_rainfall = sum(
                        value or 0
                        for value in daily_rain_values[-4:-1]
                    )
                else:
                    three_day_rainfall = daily_rainfall

                # Get month from the most recent completed day
                if len(daily_weather.get("time", [])) >= 2:
                    weather_date = daily_weather["time"][-2]
                    selected_month = int(weather_date[5:7])
                else:
                    selected_month = datetime.now().month

                # Save location and weather in session
                st.session_state.latitude = latitude
                st.session_state.longitude = longitude
                st.session_state.place_name = (
                    f"{place_name}, {admin_name}, {country_name}"
                )
                st.session_state.weather_loaded = True
                st.session_state.prediction = None

                st.session_state.daily_rainfall = float(
                    daily_rainfall
                )
                st.session_state.three_day_rainfall = float(
                    three_day_rainfall
                )
                st.session_state.selected_month = selected_month

                st.session_state.temperature = float(
                    current_weather.get("temperature_2m", 0) or 0
                )
                st.session_state.humidity = float(
                    current_weather.get("relative_humidity_2m", 0) or 0
                )
                st.session_state.wind_speed = float(
                    current_weather.get("wind_speed_10m", 0) or 0
                )

                st.success("Location and weather data loaded successfully!")

        except requests.exceptions.RequestException:
            st.error(
                "Could not connect to the location or weather service. "
                "Please check your internet connection and try again."
            )

        except Exception as error:
            st.error(f"Something went wrong: {error}")


# -----------------------------------
# SHOW LOCATION AND WEATHER
# -----------------------------------

if st.session_state.weather_loaded:

    st.subheader("📌 Selected Location")

    st.write(st.session_state.place_name)

    st.write(
        f"**Latitude:** {st.session_state.latitude:.5f}  |  "
        f"**Longitude:** {st.session_state.longitude:.5f}"
    )

    st.subheader("🌤️ Automatically Retrieved Weather")

    st.caption(
        "Weather information is retrieved automatically. "
        "You can edit the values below before prediction."
    )

    col1, col2 = st.columns(2)

    with col1:
        daily_rainfall = st.number_input(
            "Daily Rainfall (mm) - Previous Completed Day",
            min_value=0.0,
            max_value=500.0,
            value=st.session_state.daily_rainfall,
            key="daily_rainfall"
        )

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=st.session_state.temperature,
            key="temperature"
        )

    with col2:
        three_day_rainfall = st.number_input(
            "3-Day Rainfall (mm)",
            min_value=0.0,
            max_value=1000.0,
            value=st.session_state.three_day_rainfall,
            key="three_day_rainfall"
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.humidity,
            key="humidity"
        )

    wind_speed = st.number_input(
        "Wind Speed (km/h)",
        min_value=0.0,
        max_value=300.0,
        value=st.session_state.wind_speed,
        key="wind_speed"
    )

    selected_month = st.selectbox(
        "Select Month",
        range(1, 13),
        index=st.session_state.selected_month - 1,
        key="selected_month"
    )

    st.caption(
        "Note: The current ML model uses daily rainfall, "
        "3-day rainfall and month. Temperature, humidity and "
        "wind speed are displayed as additional weather information "
        "and are not used by this model yet."
    )

    # -----------------------------------
    # PREDICTION
    # -----------------------------------

    st.header("🤖 Predict Waterlogging Risk")

    if st.button("Predict Waterlogging Risk"):

        input_data = pd.DataFrame([{
            "Rainfall_mm": daily_rainfall,
            "Rainfall_3day_mm": three_day_rainfall,
            "Month": selected_month
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        st.session_state.prediction = prediction
        st.session_state.probabilities = probabilities

    # Show prediction result
    if st.session_state.prediction is not None:

        prediction = st.session_state.prediction
        probabilities = st.session_state.probabilities

        st.subheader("📊 Prediction Result")

        if prediction == "High":
            st.error("🔴 City-wide Rainfall Risk: HIGH")
            marker_color = "red"

        elif prediction == "Medium":
            st.warning("🟡 City-wide Rainfall Risk: MEDIUM")
            marker_color = "orange"

        else:
            st.success("🟢 City-wide Rainfall Risk: LOW")
            marker_color = "green"

        probability_data = pd.DataFrame({
            "Risk Level": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Model Probability")

        st.bar_chart(
            probability_data.set_index("Risk Level")
        )

        st.warning(
            "This result comes from the city-wide rainfall model. "
            "It is not a separately trained prediction for the "
            "selected area."
        )

        # -----------------------------------
        # DYNAMIC MAP
        # -----------------------------------

        st.subheader("🗺️ Selected Location on Map")

        city_map = folium.Map(
            location=[
                st.session_state.latitude,
                st.session_state.longitude
            ],
            zoom_start=14
        )

        folium.Marker(
            location=[
                st.session_state.latitude,
                st.session_state.longitude
            ],
            popup=(
                f"{st.session_state.place_name}<br>"
                f"City-wide rainfall risk: {prediction}"
            ),
            tooltip=st.session_state.place_name,
            icon=folium.Icon(
                color=marker_color,
                icon="info-sign"
            )
        ).add_to(city_map)

        folium.Circle(
            location=[
                st.session_state.latitude,
                st.session_state.longitude
            ],
            radius=350,
            color=marker_color,
            fill=True,
            fill_color=marker_color,
            fill_opacity=0.15
        ).add_to(city_map)

        st_folium(
            city_map,
            width=None,
            height=450,
            use_container_width=True
        )

        st.caption(
            "The circle is an illustrative area around the searched "
            "location, not a measured waterlogging boundary."
        )


# -----------------------------------
# RAINFALL GRAPH
# -----------------------------------

st.divider()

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
    "Dataset: NASA POWER daily rainfall data for Chattogram. "
    "Predictions are experimental estimates."
)
