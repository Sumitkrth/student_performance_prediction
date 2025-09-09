import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "student_model.pkl"
SCALER_PATH = "scaler.pkl"

# Load model & scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

def predict_score(attendance, study_hours, assignments):
    data = pd.DataFrame([[attendance, study_hours, assignments]],
                        columns=['Attendance', 'StudyHours', 'Assignments'])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    return round(prediction[0], 2)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Student Performance Predictor", page_icon="📊", layout="centered")

st.title("📊 Student Performance Predictor")
st.write("Enter student details below to predict exam performance.")

# Input fields
attendance = st.number_input("📌 Attendance (%)", min_value=0, max_value=100, value=85)
study_hours = st.number_input("📖 Study Hours per day", min_value=0.0, max_value=24.0, value=4.0)
assignments = st.number_input("📝 Assignments (%)", min_value=0, max_value=100, value=90)

# Prediction button
if st.button("🔮 Predict Exam Score"):
    result = predict_score(attendance, study_hours, assignments)
    st.success(f"🎯 Predicted Exam Score: {result}")
