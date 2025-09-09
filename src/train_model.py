import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from utils import load_data, preprocess_data, split_data

DATA_PATH = "../Data/students.csv"
MODEL_PATH = "../student_model.pkl"
SCALER_PATH = "../scaler.pkl"

def train():
    # Load data
    df = load_data(DATA_PATH)
    
    # Preprocess
    X_scaled, y, scaler = preprocess_data(df)
    
    # Split
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    print("R² Score:", r2_score(y_test, y_pred))
    print("MAE:", mean_absolute_error(y_test, y_pred))
    
    # Save model & scaler
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("✅ Model and scaler saved!")

if __name__ == "__main__":
    train()
