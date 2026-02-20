import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Load Model & Preprocessor
# -----------------------------
model = joblib.load("model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

st.title("Travel Product Prediction App")
st.write("Predict whether the customer will take the product (ProdTaken)")

# -----------------------------
# User Inputs
# -----------------------------

Age = st.number_input("Age", min_value=18, max_value=100, value=30)

TypeofContact = st.selectbox("Type of Contact", 
                             ["Company Invited", "Self Enquiry"])

CityTier = st.selectbox("City Tier", [1, 2, 3])

DurationOfPitch = st.number_input("Duration Of Pitch (minutes)", 
                                  min_value=1, max_value=120, value=10)

Occupation = st.selectbox("Occupation", 
                          ["Salaried", "Small Business", "Large Business", "Free Lancer"])

Gender = st.selectbox("Gender", ["Male", "Female"])

NumberOfFollowups = st.number_input("Number Of Followups", 
                                    min_value=0, max_value=10, value=2)

ProductPitched = st.selectbox("Product Pitched", 
                              ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

PreferredPropertyStar = st.selectbox("Preferred Property Star", 
                                     [3, 4, 5])

MaritalStatus = st.selectbox("Marital Status", 
                             ["Unmarried", "Married", "Divorced"])

NumberOfTrips = st.number_input("Number Of Trips", 
                                min_value=0, max_value=50, value=2)

Passport = st.selectbox("Passport", [0, 1])

PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 
                                    min_value=1, max_value=5, value=3)

OwnCar = st.selectbox("Own Car", [0, 1])

Designation = st.selectbox("Designation", 
                           ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

MonthlyIncome = st.number_input("Monthly Income", 
                                min_value=1000, max_value=500000, value=25000)

TotalVisiting = st.number_input("Total Visiting", 
                                min_value=0, max_value=20, value=2)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    input_data = pd.DataFrame({
        'Age': [Age],
        'TypeofContact': [TypeofContact],
        'CityTier': [CityTier],
        'DurationOfPitch': [DurationOfPitch],
        'Occupation': [Occupation],
        'Gender': [Gender],
        'NumberOfFollowups': [NumberOfFollowups],
        'ProductPitched': [ProductPitched],
        'PreferredPropertyStar': [PreferredPropertyStar],
        'MaritalStatus': [MaritalStatus],
        'NumberOfTrips': [NumberOfTrips],
        'Passport': [Passport],
        'PitchSatisfactionScore': [PitchSatisfactionScore],
        'OwnCar': [OwnCar],
        'Designation': [Designation],
        'MonthlyIncome': [MonthlyIncome],
        'TotalVisiting': [TotalVisiting]
    })

    # Apply preprocessing
    transformed_data = preprocessor.transform(input_data)

    # Predict
    prediction = model.predict(transformed_data)[0]
    probability = model.predict_proba(transformed_data)[0][1]

    # Output
    if prediction == 1:
        st.success(f"Customer is likely to take the product ✅")
    else:
        st.error(f"Customer is NOT likely to take the product ❌")

    st.write(f"Probability of Taking Product: {round(probability*100,2)} %")
