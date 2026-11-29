import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Tourism Package Predictor", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Wellness Tourism Package Purchase Prediction")
st.write(
    "Enter customer details and sales interaction attributes below to predict "
    "whether the customer will purchase the Wellness Tourism Package."
)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=80, value=35)
    typeof_contact = st.selectbox(
        "Type of Contact", ["Self Enquiry", "Company Invited"]
    )
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox(
        "Occupation",
        ["Salaried", "Small Business", "Large Business", "Free Lancer"],
    )
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox(
        "Marital Status", ["Married", "Single", "Divorced"]
    )
    designation = st.selectbox(
        "Designation",
        ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
    )
    monthly_income = st.number_input(
        "Monthly Income", min_value=1000.0, max_value=150000.0, value=22000.0, step=500.0
    )
    own_car = st.selectbox("Own Car", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col2:
    passport = st.selectbox("Valid Passport", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    num_person_visiting = st.slider("Number of Persons Visiting", 1, 5, 3)
    num_children_visiting = st.slider("Number of Children Visiting (under 5)", 0, 3, 0)
    num_trips = st.number_input("Average Annual Trips", min_value=1, max_value=25, value=3)
    preferred_star = st.selectbox("Preferred Property Star Rating", [3.0, 4.0, 5.0])
    product_pitched = st.selectbox(
        "Product Pitched",
        ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"],
    )
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    num_followups = st.slider("Number of Follow-ups", 1, 6, 3)
    duration_of_pitch = st.number_input(
        "Duration of Pitch (minutes)", min_value=1.0, max_value=150.0, value=15.0
    )

input_data = pd.DataFrame(
    [
        {
            "Age": float(age),
            "TypeofContact": typeof_contact,
            "CityTier": int(city_tier),
            "DurationOfPitch": float(duration_of_pitch),
            "Occupation": occupation,
            "Gender": gender,
            "NumberOfPersonVisiting": int(num_person_visiting),
            "NumberOfFollowups": float(num_followups),
            "ProductPitched": product_pitched,
            "PreferredPropertyStar": float(preferred_star),
            "MaritalStatus": marital_status,
            "NumberOfTrips": float(num_trips),
            "Passport": int(passport),
            "PitchSatisfactionScore": int(pitch_satisfaction),
            "OwnCar": int(own_car),
            "NumberOfChildrenVisiting": float(num_children_visiting),
            "Designation": designation,
            "MonthlyIncome": float(monthly_income),
        }
    ]
)

if st.button("Predict Purchase Likelihood"):
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    if prediction == 1:
        st.success(
            f"Prediction: **Likely to Purchase** (Probability: {probability:.2%})"
        )
    else:
        st.info(
            f"Prediction: **Unlikely to Purchase** (Probability: {probability:.2%})"
        )
