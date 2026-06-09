import os
import pandas as pd
import numpy as np
try:
    from utils import DATASET_PATH
except ImportError:
    from src.utils import DATASET_PATH

def generate_placement_dataset(num_records=5000, seed=42):
    """Generates a realistic student placement dataset with correlations."""
    np.random.seed(seed)
    
    print(f"Generating {num_records} mock student records...")
    
    # 1. Continuous feature generation
    cgpa = np.random.uniform(5.5, 9.8, num_records)
    attendance = np.random.uniform(65.0, 99.0, num_records)
    aptitude_score = np.random.uniform(40.0, 98.0, num_records)
    
    # 2. Discrete rating features (1 to 5 scale)
    technical_skills = np.random.choice([1, 2, 3, 4, 5], size=num_records, p=[0.1, 0.25, 0.35, 0.20, 0.1])
    communication_skills = np.random.choice([1, 2, 3, 4, 5], size=num_records, p=[0.08, 0.22, 0.40, 0.20, 0.1])
    
    # 3. Discrete count features
    internships = np.random.choice([0, 1, 2, 3], size=num_records, p=[0.5, 0.35, 0.12, 0.03])
    certifications = np.random.choice([0, 1, 2, 3, 4, 5], size=num_records, p=[0.3, 0.35, 0.2, 0.1, 0.04, 0.01])
    projects = np.random.choice([0, 1, 2, 3, 4, 5], size=num_records, p=[0.2, 0.4, 0.25, 0.1, 0.04, 0.01])
    
    # 4. Synthesizing Placement Status based on a logical score + noise
    # Standardizing inputs to [0, 1] range to apply weights
    cgpa_norm = (cgpa - 5.5) / (9.8 - 5.5)
    attendance_norm = (attendance - 65.0) / (99.0 - 65.0)
    tech_norm = (technical_skills - 1) / 4.0
    comm_norm = (communication_skills - 1) / 4.0
    aptitude_norm = (aptitude_score - 40.0) / (98.0 - 40.0)
    internship_norm = internships / 3.0
    cert_norm = certifications / 5.0
    project_norm = projects / 5.0
    
    # Compute composite score
    score = (
        0.30 * cgpa_norm +
        0.15 * attendance_norm +
        0.15 * tech_norm +
        0.10 * comm_norm +
        0.10 * aptitude_norm +
        0.10 * internship_norm +
        0.05 * cert_norm +
        0.05 * project_norm
    )
    
    # Add minor noise
    noise = np.random.normal(0, 0.08, num_records)
    placement_probability = score + noise
    
    # Threshold for placement (e.g. top 55% get placed)
    threshold = 0.46
    placement_status = (placement_probability >= threshold).astype(int)
    
    # Check balance
    placed_ratio = np.mean(placement_status)
    print(f"Dataset generated. Placed students: {placed_ratio:.2%} ({sum(placement_status)} records)")
    
    # Create DataFrame
    df = pd.DataFrame({
        'CGPA': np.round(cgpa, 2),
        'Attendance': np.round(attendance, 1),
        'Technical_Skills': technical_skills,
        'Communication_Skills': communication_skills,
        'Internship_Experience': internships,
        'Certifications': certifications,
        'Aptitude_Score': np.round(aptitude_score, 1),
        'Projects_Completed': projects,
        'Placement_Status': placement_status
    })
    
    # Save CSV
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Dataset saved to {DATASET_PATH}")
    return df

if __name__ == '__main__':
    generate_placement_dataset()
