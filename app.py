import streamlit as st
import pandas as pd
import joblib

# -------------------------------------
# 1. Load Model and Encoders
# -------------------------------------
model = joblib.load("car_price_model_compressed.pkl")
encoders = joblib.load("label_encoders.pkl")
# -------------------------------------
# 2. Streamlit UI
# -------------------------------------
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Car Price Prediction App")
st.markdown("### Enter car details below to get an estimated price:")

# Input fields
model_name = st.selectbox("Model", encoders['model'].classes_)
year = st.slider("Year", 2000, 2025, 2018)
transmission = st.selectbox("Transmission", encoders['transmission'].classes_)
mileage = st.number_input("Mileage (miles)", min_value=0, value=10000)
fuel_type = st.selectbox("Fuel Type", encoders['fuelType'].classes_)
tax = st.number_input("Tax (£)", min_value=0, value=150)
mpg = st.number_input("Miles Per Gallon (MPG)", min_value=0.0, value=50.0)
engine_size = st.number_input("Engine Size (L)", min_value=0.0, value=1.0)

# -------------------------------------
# 3. Prepare input
# -------------------------------------
encoded_input = {
    'model': encoders['model'].transform([model_name])[0],
    'year': year,
    'transmission': encoders['transmission'].transform([transmission])[0],
    'mileage': mileage,
    'fuelType': encoders['fuelType'].transform([fuel_type])[0],
    'tax': tax,
    'mpg': mpg,
    'engineSize': engine_size
}

input_df = pd.DataFrame([encoded_input])

# -------------------------------------
# 4. Predict
# -------------------------------------
if st.button("🔮 Predict Price"):
    price = model.predict(input_df)[0]
    st.success(f"💰 Estimated Car Price: £{price:,.2f}")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Random Forest Regressor")
