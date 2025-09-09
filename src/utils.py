import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    """Load dataset from CSV file"""
    return pd.read_csv(path)

def preprocess_data(df):
    """Split features & target, then scale"""
    X = df[['Attendance', 'StudyHours', 'Assignments']]
    y = df['ExamScore']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler

def split_data(X, y, test_size=0.2, random_state=42):
    """Split dataset into train & test"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
