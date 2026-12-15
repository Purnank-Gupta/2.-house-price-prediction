

import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

/* Hide Record screen option */
button[title="Record screen"] {
    display: none !important;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# Load trained model and default values
model = joblib.load('house_price_model.pkl')
default_values = joblib.load('default_values.pkl')

# Application title
st.title("House Price Prediction")
st.write("Predict house prices using Machine Learning.")

st.subheader("Enter House Details")

# User inputs
quality = st.number_input("Overall Quality", 1, 10, 7)
area = st.number_input("Living Area (sq ft)", 300, 6000, 1710)
bedrooms = st.number_input("Bedrooms", 0, 10, 3)
bathrooms = st.number_input("Full Bathrooms", 0, 5, 2)
garage = st.number_input("Garage Cars", 0, 5, 2)
year = st.number_input("Year Built", 1800, 2026, 2003)

# Prediction
if st.button("Predict Price"):

    input_data = default_values.copy()

    input_data['OverallQual'] = quality
    input_data['GrLivArea'] = area
    input_data['BedroomAbvGr'] = bedrooms
    input_data['FullBath'] = bathrooms
    input_data['GarageCars'] = garage
    input_data['YearBuilt'] = year

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    st.success(
        f"Predicted House Price: ${prediction[0]:,.2f}"
    )
