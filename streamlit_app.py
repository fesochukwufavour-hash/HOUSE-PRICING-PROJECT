import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

@st.cache_resource
def load_model():
    return joblib.load("house_model.pkl")

model = load_model()

st.title("🏠 California House Price Predictor")
st.write("Enter the details of a district to see the predicted median house price.")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input("Median income (in $10,000s)", min_value=0.5, max_value=15.0, value=3.5, step=0.1)
    house_age = st.number_input("House age (years)", min_value=1.0, max_value=52.0, value=25.0, step=1.0)
    ave_rooms = st.number_input("Average rooms per household", min_value=1.0, max_value=19.0, value=5.0, step=0.1)

with col2:
    ave_occup = st.number_input("Average occupants per household", min_value=1.0, max_value=9.0, value=3.0, step=0.1)
    latitude = st.number_input("Latitude", min_value=32.5, max_value=42.0, value=34.0, step=0.01)
    longitude = st.number_input("Longitude", min_value=-124.4, max_value=-114.3, value=-118.3, step=0.01)

st.caption("Location examples: Los Angeles (34.05, -118.24), San Francisco (37.77, -122.42), "
           "San Diego (32.72, -117.16), Sacramento (38.58, -121.49).")

if st.button("Predict price"):
    data = pd.DataFrame({
        "MedInc": [med_inc],
        "HouseAge": [house_age],
        "AveRooms": [ave_rooms],
        "AveOccup": [ave_occup],
        "Latitude": [latitude],
        "Longitude": [longitude],
    })
    prediction = model.predict(data)[0]
    price = max(prediction, 0) * 100000
    st.success(f"Predicted median house price: ${price:,.0f}")
    st.caption("Note: this dataset comes from the 1990 California census, "
               "so prices are historical and not today's market prices.")