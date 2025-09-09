import joblib
import pandas as pd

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

if __name__ == "__main__":
    # Take user input
    attendance = float(input("Enter Attendance (%): "))
    study_hours = float(input("Enter Study Hours per day: "))
    assignments = float(input("Enter Assignment Score (%): "))
    
    result = predict_score(attendance, study_hours, assignments)
    print(f"\n🎯 Predicted Exam Score: {result}")
