import os
import sys

# Add the 'src' directory to Python's system path to allow pickle deserialization of custom preprocessing classes
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import sqlite3
import csv
from io import BytesIO, StringIO
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename

# Import local modules
from src.utils import (
    get_hardware_info, ensure_directories, DATABASE_PATH, UPLOAD_FOLDER, 
    MODEL_PATH, PREPROCESSOR_PATH, BERT_MODEL_DIR, LORA_ADAPTER_DIR
)
from src.dataset_generator import generate_placement_dataset
from src.train_model import train_and_evaluate_models
from src.train_bert_lora import run_lora_fine_tuning
from src.placement_predictor import PlacementPredictor
from src.resume_analyzer import ResumeAnalyzer
from src.recommendation_engine import CareerRecommendationEngine
from src.dashboard import get_dashboard_metrics

# Initialize system directories
ensure_directories()

app = Flask(__name__)
app.secret_key = "nvidia_coe_placement_secret_key"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB Max File Size

# Initialize predictors and analyzers lazily or check if models exist
predictor = None
analyzer = None
recommender = None

def init_components():
    global predictor, analyzer, recommender
    if predictor is None:
        predictor = PlacementPredictor()
    if analyzer is None:
        analyzer = ResumeAnalyzer()
    if recommender is None:
        recommender = CareerRecommendationEngine()

def init_db():
    """Initializes SQLite database and creates student_records table."""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS student_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT NOT NULL,
            cgpa REAL NOT NULL,
            attendance REAL NOT NULL,
            technical_skills INTEGER NOT NULL,
            communication_skills INTEGER NOT NULL,
            internship_experience INTEGER NOT NULL,
            certifications INTEGER NOT NULL,
            aptitude_score REAL NOT NULL,
            projects_completed INTEGER NOT NULL,
            placement_status TEXT,
            placement_probability INTEGER,
            confidence_score INTEGER,
            recommendation_summary TEXT,
            predicted_domain TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

# Initialize DB on load
init_db()

# Global template context processor to inject hardware status on all pages
@app.context_processor
def inject_hardware():
    return {
        "hardware": get_hardware_info()
    }

# --- Routes ---

@app.route('/')
def home():
    init_components()
    return render_template('index.html', active_page='home')

@app.route('/about')
def about():
    init_components()
    return render_template('about.html', active_page='about')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    init_components()
    if request.method == 'POST':
        # 1. Parse fields
        student_name = request.form.get('student_name', 'Anonymous Candidate')
        cgpa = float(request.form.get('cgpa', 8.0))
        attendance = float(request.form.get('attendance', 80.0))
        certifications = int(request.form.get('certifications', 0))
        internships = int(request.form.get('internships', 0))
        technical_skills = int(request.form.get('technical_skills', 3))
        communication_skills = int(request.form.get('communication_skills', 3))
        aptitude_score = float(request.form.get('aptitude_score', 70.0))
        projects = int(request.form.get('projects', 2))
        
        # Build student data vector
        student_data = {
            'cgpa': cgpa,
            'attendance': attendance,
            'technical_skills': technical_skills,
            'communication_skills': communication_skills,
            'internships': internships,
            'certifications': certifications,
            'aptitude_score': aptitude_score,
            'projects': projects,
            'student_name': student_name
        }
        
        # 2. Run prediction
        res = predictor.predict(student_data)
        
        if not res.get('success'):
            flash(res.get('error', 'Prediction failed.'), 'danger')
            return redirect(url_for('predict'))
            
        # 3. Save to SQLite database
        try:
            conn = sqlite3.connect(DATABASE_PATH)
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO student_records (
                    student_name, cgpa, attendance, technical_skills, communication_skills, 
                    internship_experience, certifications, aptitude_score, projects_completed, 
                    placement_status, placement_probability, confidence_score, recommendation_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_name, cgpa, attendance, technical_skills, communication_skills, 
                internships, certifications, aptitude_score, projects,
                res['placement_status'], res['placement_probability'], res['confidence_score'],
                res['recommendation_summary']
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error saving to database: {e}")
            
        return render_template('result.html', result=res, student=student_data)
        
    return render_template('predict.html', active_page='predict')

@app.route('/resume', methods=['GET', 'POST'])
def resume():
    init_components()
    analysis_result = None
    error_msg = None
    
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'resume' not in request.files:
            error_msg = "No file parts in form submission."
        else:
            file = request.files['resume']
            if file.filename == '':
                error_msg = "No file selected for analysis."
            elif file:
                # Validate extension
                filename = secure_filename(file.filename)
                ext = filename.split('.')[-1].lower()
                
                if ext not in ['pdf', 'docx', 'doc']:
                    error_msg = "Unsupported file format. Please upload PDF or DOCX."
                else:
                    # Save file
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(file_path)
                    
                    # Run resume auditor using BERT/Heuristics
                    analysis = analyzer.analyze_resume(file_path)
                    
                    if not analysis.get('success'):
                        error_msg = analysis.get('error', 'Analysis failed.')
                    else:
                        analysis_result = analysis
                        
                        # Save candidate details to SQLite DB
                        try:
                            # Derive a probability estimation for database placement summary table
                            # e.g., if resume score is high, map to some placement metrics
                            est_placed = "Placed" if analysis['score'] >= 75 else "Not Placed"
                            est_prob = analysis['score'] # Proxy for placement probability in list view
                            
                            conn = sqlite3.connect(DATABASE_PATH)
                            cursor = conn.cursor()
                            cursor.execute("""
                                INSERT INTO student_records (
                                    student_name, cgpa, attendance, technical_skills, communication_skills, 
                                    internship_experience, certifications, aptitude_score, projects_completed, 
                                    placement_status, placement_probability, confidence_score, 
                                    recommendation_summary, predicted_domain
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """, (
                                f"Candidate: {filename.split('.')[0][:20]}", 8.0, 85.0, 3, 3, 
                                1, 2, 75.0, 3,
                                est_placed, est_prob, 70, 
                                f"Resume Audit: Score={analysis['score']}. Domain={analysis['domain']}", 
                                analysis['domain']
                            ))
                            conn.commit()
                            conn.close()
                        except Exception as e:
                            print(f"Error saving resume candidate: {e}")
                            
    return render_template('resume.html', active_page='resume', analysis=analysis_result, error=error_msg)

@app.route('/recommendations', methods=['GET', 'POST'])
def recommendations():
    init_components()
    rec_result = None
    error_msg = None
    
    # Process both GET parameters (redirected from predict/resume) and POST fields
    if request.method == 'POST' or request.args.get('student_name'):
        student_name = request.values.get('student_name', 'Anonymous Student')
        domain = request.values.get('domain', request.values.get('target_domain', 'Software Engineer'))
        
        # Clean domain names from underscores if any
        domain = domain.replace('_', ' ')
        
        cgpa_str = request.values.get('cgpa', '8.0')
        cgpa = float(cgpa_str) if cgpa_str else 8.0
        
        skills_raw = request.values.get('skills', '')
        skills = [s.strip().lower() for s in skills_raw.split(',') if s.strip()] if skills_raw else []
        
        try:
            # Call recommendations generator
            rec_result = recommender.generate_recommendations(domain, student_name, skills, cgpa)
        except Exception as e:
            error_msg = f"Recommendation generation failed: {e}"
            
    return render_template('recommendations.html', active_page='recommend', recommendation=rec_result, error=error_msg)

@app.route('/dashboard')
def dashboard():
    init_components()
    stats, chart_data = get_dashboard_metrics()
    return render_template('dashboard.html', active_page='dashboard', stats=stats, chart_data=chart_data)

@app.route('/admin')
def admin():
    init_components()
    
    # Load model info
    model_info = None
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                model_info = pickle.load(f)
        except Exception as e:
            print(f"Error loading model meta: {e}")
            
    # Load database entries
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Fetch latest 100 entries
    records = cursor.execute("SELECT * FROM student_records ORDER BY id DESC LIMIT 100").fetchall()
    conn.close()
    
    return render_template('admin.html', active_page='admin', records=records, model_info=model_info)

@app.route('/admin/delete/<int:rec_id>', methods=['POST'])
def delete_record(rec_id):
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM student_records WHERE id = ?", (rec_id,))
        conn.commit()
        conn.close()
        flash(f"Student record ID {rec_id} deleted successfully.", "success")
    except Exception as e:
        flash(f"Failed to delete record: {e}", "danger")
    return redirect(url_for('admin'))

@app.route('/admin/export')
def export_csv():
    """Queries all records and streams them as a CSV file download."""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM student_records ORDER BY id ASC")
        rows = cursor.fetchall()
        column_names = [description[0] for description in cursor.description]
        conn.close()
        
        # Write CSV into string stream
        si = StringIO()
        cw = csv.writer(si)
        cw.writerow(column_names)
        cw.writerows(rows)
        
        output = BytesIO()
        output.write(si.getvalue().encode('utf-8'))
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name='placement_predictions_report.csv'
        )
    except Exception as e:
        flash(f"Failed to export CSV: {e}", "danger")
        return redirect(url_for('admin'))

@app.route('/admin/train-ml', methods=['POST'])
def train_ml():
    """Generates dataset and retrains machine learning models."""
    global predictor
    try:
        # 1. Regenerate dataset
        generate_placement_dataset()
        
        # 2. Train and select model
        train_and_evaluate_models()
        
        # 3. Reload predictor model parameters
        if predictor:
            predictor.load_models()
            
        flash("Baseline placement dataset generated & models retrained successfully! Best classifier loaded.", "success")
    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f"ML Pipeline Training failed: {e}", "danger")
    return redirect(url_for('admin'))

@app.route('/admin/train-bert', methods=['POST'])
def train_bert():
    """Runs sequence classifier BERT adapter fine-tuning using PEFT LoRA."""
    global analyzer
    try:
        # Train PEFT adapter
        run_lora_fine_tuning()
        
        # Reload analyzer weights
        if analyzer:
            analyzer.load_model()
            
        flash("BERT Adapter fine-tuning completed successfully! PEFT parameters updated.", "success")
    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f"BERT PEFT LoRA training failed: {e}", "danger")
    return redirect(url_for('admin'))

import pickle  # Import required inside app scope for checking models
if __name__ == '__main__':
    # Initialize components before running
    # If model is not trained yet, run training dynamically on startup to ensure files exist
    if not os.path.exists(MODEL_PATH):
        print("First-time setup: training baseline placement prediction models...")
        try:
            generate_placement_dataset()
            train_and_evaluate_models()
        except Exception as e:
            print(f"Error training models on startup: {e}")
            
    app.run(debug=True, host='0.0.0.0', port=5000)
