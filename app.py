import streamlit as st
import joblib
import numpy as np

# Load model, scaler, and encoder
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("city_encoder.pkl")

st.set_page_config(page_title="Student Depression Risk Checker", layout="centered")

st.title("🎓 Student Depression Risk Checker")
st.write("Fill out the survey below to check if you may be at risk of depression.")

# --- City options from encoder ---
city_options = [c.split("_", 1)[1] for c in encoder.get_feature_names_out(["City"])]

# --- Survey Inputs ---
city = st.selectbox("City", city_options)
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 15, 30, 20)
academic_pressure = st.slider("Academic Pressure (1-10)", 1, 10, 5)
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, step=0.1)
study_satisfaction = st.slider("Study Satisfaction (1-5)", 1, 5, 3)
sleep_duration = st.selectbox("Sleep Duration", [
    "Less than 5 hours",
    "5-6 hours",
    "7-8 hours",
    "More than 8 hours"
])
dietary_habits = st.selectbox("Dietary Habits", ["Healthy", "Unhealthy", "Moderate"])
suicidal_thoughts = st.radio("Have you ever had suicidal thoughts?", ["Yes", "No"])
study_hours = st.slider("Work/Study Hours per day", 0, 18, 6)
financial_stress = st.slider("Financial Stress (1-10)", 1, 10, 5)
family_history = st.radio("Family history of mental illness?", ["Yes", "No"])
degree = st.selectbox("Degree", ["Graduated", "Post Graduated", "Higher Secondary"])

if st.button("Check Risk"):
    # Map inputs
    gender = 0 if gender == "Male" else 1
    sleep_map = {"Less than 5 hours": 0, "5-6 hours": 1, "7-8 hours": 2, "More than 8 hours": 3}
    sleep_duration = sleep_map[sleep_duration]
    diet_map = {"Healthy": 0, "Unhealthy": 1, "Moderate": 2}
    dietary_habits = diet_map[dietary_habits]
    degree_map = {"Graduated": 0, "Post Graduated": 1, "Higher Secondary": 2}
    degree = degree_map[degree]
    suicidal_thoughts = 1 if suicidal_thoughts == "Yes" else 0
    family_history = 1 if family_history == "Yes" else 0

    # Base features (before adding city encoding)
    base_features = np.array([[gender, age, academic_pressure, cgpa, study_satisfaction,
                               sleep_duration, dietary_habits, suicidal_thoughts,
                               study_hours, financial_stress, family_history, degree]],
                             dtype=np.float64)

    # City encoding
    city_encoded = encoder.transform([[city]])

    # Combine base features + city one-hot features
    full_features = np.hstack([base_features, city_encoded])

    # Scale
    full_features_scaled = scaler.transform(full_features)

    # Predict
    pred = model.predict(full_features_scaled)[0]
    prob = model.predict_proba(full_features_scaled)[0][1] * 100

    if pred == 1:
        st.error(f"⚠️ High risk of depression detected ({prob:.2f}% probability). Please seek professional help.")
    else:
        st.success(f"✅ Low risk detected ({100 - prob:.2f}% probability). Keep maintaining healthy habits.")

st.caption("⚠️ This tool is for informational purposes only and is not a substitute for professional medical advice.")
