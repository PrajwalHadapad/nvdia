import os
import sys
import pickle
import pandas as pd

# Append parent directory to sys.path to resolve pickle deserialization of 'preprocess' module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from utils import MODEL_PATH, PREPROCESSOR_PATH
    from preprocess import StudentDataPreprocessor
except ImportError:
    from src.utils import MODEL_PATH, PREPROCESSOR_PATH
    from src.preprocess import StudentDataPreprocessor

class PlacementPredictor:
    def __init__(self):
        self.model_data = None
        self.preprocessor = None
        self.is_loaded = False
        self.load_models()
        
    def load_models(self):
        """Loads the saved ML model and preprocessor files."""
        try:
            if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
                with open(MODEL_PATH, 'rb') as f:
                    self.model_data = pickle.load(f)
                with open(PREPROCESSOR_PATH, 'rb') as f:
                    self.preprocessor = pickle.load(f)
                self.is_loaded = True
                print(f"Prediction model ({self.model_data['model_name']}) and Preprocessor loaded successfully.")
            else:
                print("Model or Preprocessor files not found. Please run train_model.py first.")
        except Exception as e:
            print(f"Error loading placement predictor models: {e}")

    def predict(self, student_data):
        """
        Runs prediction for student records.
        student_data: Dict or DataFrame containing CGPA, Attendance, Technical_Skills, 
                     Communication_Skills, Internship_Experience, Certifications, 
                     Aptitude_Score, Projects_Completed.
        """
        if not self.is_loaded:
            # Attempt reloading
            self.load_models()
            if not self.is_loaded:
                return {
                    "success": False,
                    "error": "Prediction models are not trained or loaded. Please train models from Admin/Setup first."
                }
                
        try:
            # 1. Convert input to DataFrame
            if isinstance(student_data, dict):
                df_input = pd.DataFrame([student_data])
            else:
                df_input = student_data.copy()
                
            # Rename columns if needed to match standard
            column_mapping = {
                'cgpa': 'CGPA',
                'attendance': 'Attendance',
                'technical_skills': 'Technical_Skills',
                'communication_skills': 'Communication_Skills',
                'internships': 'Internship_Experience',
                'certifications': 'Certifications',
                'aptitude_score': 'Aptitude_Score',
                'projects': 'Projects_Completed'
            }
            df_input = df_input.rename(columns=column_mapping)
            
            # 2. Preprocess input
            X_scaled = self.preprocessor.transform(df_input)
            
            # 3. Model inference
            model = self.model_data['model']
            prediction = model.predict(X_scaled)[0]
            
            # Predict probability if model supports it
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_scaled)[0]
                prob_placed = probs[1]
            else:
                prob_placed = 1.0 if prediction == 1 else 0.0
                
            # Confidence Score is modeled based on proximity to prediction margins
            confidence = abs(prob_placed - 0.5) * 2.0  # scaled [0, 1]
            
            # 4. Craft summary recommendation
            status_text = "Placed" if prediction == 1 else "Not Placed"
            prob_percent = int(round(prob_placed * 100))
            conf_percent = int(round(confidence * 100))
            
            # Recommendation summaries
            if prediction == 1:
                summary = (
                    f"Excellent profile! Based on your parameters, the system predicts a high probability "
                    f"({prob_percent}%) of placement with a confidence score of {conf_percent}%. "
                    f"Maintain your CGPA, polish your presentation skills, and focus on product interviews."
                )
            else:
                summary = (
                    f"The analysis predicts your placement is currently 'Unplaced' (Placement probability: {prob_percent}%). "
                    f"To flip this prediction, consider boosting your Aptitude score, completing one additional project, "
                    f"and obtaining industry-standard certifications in your chosen domain."
                )
                
            return {
                "success": True,
                "placement_status": status_text,
                "placement_probability": prob_percent,
                "confidence_score": conf_percent,
                "recommendation_summary": summary,
                "model_used": self.model_data['model_name']
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "error": f"Inference execution failed: {e}"
            }
