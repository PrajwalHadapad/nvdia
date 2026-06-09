import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
try:
    from utils import PREPROCESSOR_PATH
except ImportError:
    from src.utils import PREPROCESSOR_PATH

class StudentDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = [
            'CGPA', 'Attendance', 'Technical_Skills', 'Communication_Skills',
            'Internship_Experience', 'Certifications', 'Aptitude_Score', 
            'Projects_Completed', 'Skill_Ratio'
        ]
        
    def fit_transform(self, df):
        """Preprocesses the raw dataframe, fits the scaler, and returns clean X and y."""
        df_clean = df.copy()
        
        # 1. Missing Value Handling (Sanity check)
        for col in df_clean.columns:
            if df_clean[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else "")
                
        # 2. Feature Engineering
        # Skill_Ratio = Technical_Skills * Communication_Skills
        df_clean['Skill_Ratio'] = df_clean['Technical_Skills'] * df_clean['Communication_Skills']
        
        X = df_clean[self.feature_columns]
        y = df_clean['Placement_Status']
        
        # 3. Feature Scaling
        X_scaled = self.scaler.fit_transform(X)
        
        # Save preprocessor for online prediction inference
        self.save_preprocessor()
        
        return X_scaled, y

    def transform(self, df):
        """Preprocesses inputs for inference using pre-fitted parameters."""
        df_clean = df.copy()
        # Fallback missing value checks
        for col in self.feature_columns:
            if col not in df_clean.columns and col != 'Skill_Ratio':
                df_clean[col] = 0.0
        
        # Feature engineering
        df_clean['Skill_Ratio'] = df_clean['Technical_Skills'] * df_clean['Communication_Skills']
        
        X = df_clean[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        return X_scaled

    def save_preprocessor(self):
        """Persists the preprocessor object."""
        with open(PREPROCESSOR_PATH, 'wb') as f:
            pickle.dump(self, f)
        print(f"Preprocessor saved successfully to {PREPROCESSOR_PATH}")

def load_preprocessor():
    """Loads the preprocessor object."""
    with open(PREPROCESSOR_PATH, 'rb') as f:
        preprocessor = pickle.load(f)
    return preprocessor
