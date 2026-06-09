# AI-Powered Student Placement Prediction & Career Recommendation System

An advanced AI-powered web application that predicts student placement probabilities, analyzes and audits resumes, identifies core technical skill gaps, and provides generative AI career advice and roadmaps. Built for the **NVIDIA AI Centre of Excellence Internship Program**.

The application automatically scales its compute workloads to **NVIDIA GPU (CUDA)** devices when available, and falls back to CPU-only execution without crashes when GPU systems are not present.

---

## System Architecture

```mermaid
graph TD
    User([User / Candidate]) -->|Upload Resume PDF/DOCX| WebUI[Flask Web Interface]
    User -->|Enter Academic Metrics CGPA, Projects, etc| WebUI
    
    subgraph Backend [Flask Application Backend]
        WebUI -->|Route Request| Controllers[Controllers & Routers]
        Controllers -->|Save / Query| SQLite[(SQLite Database database.db)]
        
        subgraph Machine Learning Pipeline
            Controllers -->|Academic Features| Predictor[Placement Predictor Engine]
            Predictor -->|Loads Model| MLModel[placement_model.pkl]
            MLModel -->|RF / DT / LR| Classify[Placement Forecast & Probabilities]
        end
        
        subgraph Deep Learning Resume Auditor
            Controllers -->|Parsed Resume Text| BERTClassifier[BERT PEFT LoRA Classifier]
            BERTClassifier -->|Loads Adapter| LoRAAdapter[models/lora_adapter]
            BERTClassifier -->|Extracts & Compares| SkillGap[Skill Gap Auditor]
            SkillGap -->|Compares| Dict[(Skills Dictionary)]
        end
        
        subgraph Generative AI Recommendation Engine
            SkillGap -->|Gaps & Domain Profile| RecommendationEngine[AI Career Advisor]
            RecommendationEngine -->|Prompts| GPT2[HF distilgpt2 Causal LM]
            RecommendationEngine -->|Fallback Heuristic| Heuristics[Advisor Templates]
        end
    end
    
    Classify -->|Forecast JSON| Dashboard[Interactive Analytics dashboard.html]
    BERTClassifier -->|Domain & Audit JSON| Dashboard
    RecommendationEngine -->|Milestones & Roadmaps| Dashboard
    Dashboard -->|Chart.js / Bootstrap| User
```

---

## Core Features
1. **Placement Probability Engine:** Automatically trains, optimizes, and contrasts Random Forest, Decision Tree, and Logistic Regression models. The best model is dynamically selected to serve inference.
2. **BERT Resume Auditor (PEFT LoRA):** Uploads PDF and DOCX files. Classifies the resume's profile domain (Software Engineer, Data Scientist, Web Developer, or DevOps Engineer) using a fine-tuned BERT classification head.
3. **Skill Gap Auditor:** Cross-references the extracted profile skills with standard industry profiles, identifying exactly what libraries, platforms, and methods the student is missing.
4. **AI Career Advisor (Generative NLP):** Employs Hugging Face `distilgpt2` to generate custom advisory text. It outlines certification pathways, recommended internships, and structured learning roadmaps.
5. **Hardware Adaptive Badge:** Automatically displays a **"GPU Mode Active"** or **"CPU Mode Active"** banner based on NVIDIA CUDA hardware checks.
6. **Analytics Dashboard:** Visualizes placement splits, parameter charts, skill comparisons, and CGPA trends dynamically using Chart.js.
7. **Admin Control Panel:** Manage student records, delete test entries, stream reports as a CSV download, and trigger ML dataset regeneration or BERT fine-tuning with a single click.

---

## Directory Structure
```
placement-ai-system/
├── static/
│   ├── css/
│   │   └── styles.css          # Premium Dark/Light theme stylesheet
│   ├── js/
│   │   └── main.js            # Client-side theme triggers and upload validators
│   └── images/                # Matplotlib evaluation graphs (Confusion matrix, etc)
│
├── templates/
│   ├── base.html              # HTML layout boilerplate with theme toggle & GPU badges
│   ├── index.html             # Homepage overview and tech summary
│   ├── about.html             # Concept explanation (LoRA math, BERT attention)
│   ├── predict.html           # Prediction form input
│   ├── result.html            # Score meters and predictor summary
│   ├── resume.html            # Resume drag-and-drop audit panel
│   ├── recommendations.html   # Advisor panel showing timeline steps
│   └── admin.html             # Database tables and retraining triggers
│
├── dataset/
│   └── placement_dataset.csv  # 5,000 synthesized student rows
│
├── uploads/                   # Temporary directory for resume parsing
│
├── models/
│   ├── placement_model.pkl    # Serialized best ML classifier + metrics
│   ├── preprocessor.pkl       # Fitted standard scaling pipeline
│   ├── bert_model/            # Base BERT configuration
│   └── lora_adapter/          # LoRA weights adapter weights
│
├── src/
│   ├── dataset_generator.py   # Synthesizes correlations
│   ├── preprocess.py          # Scaling and feature engineering
│   ├── train_model.py         # Fits ML classifiers and writes charts
│   ├── train_bert_lora.py     # LoRA adapter sequence fine-tuning
│   ├── placement_predictor.py # Inference connector
│   ├── resume_analyzer.py     # Text parses and skill gap audits
│   ├── recommendation_engine.py # HF text generators
│   ├── generate_report_pdf.py # Compiles report.pdf
│   └── utils.py               # Hardware detection and path checkers
│
├── app.py                     # Main Flask runner and database controller
├── requirements.txt           # Dependency requirements list
├── report.md                  # Detailed Markdown report
├── report.pdf                 # Generated PDF report
└── README.md                  # Setup and architecture handbook
```

---

## Local Development & Setup

### 1. Prerequisites
- **Python:** Version 3.8 to 3.11 recommended.
- **NVIDIA GPU (Optional):** CUDA Toolkit installed for GPU acceleration support.

### 2. Setup steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/placement-ai-system.git
   cd placement-ai-system
   ```

2. **Create a Virtual Environment (Recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize Models & Pre-train Pipeline:**
   Before running the web app, you must generate the dataset and train the machine learning models. You can do this by running:
   ```bash
   # Generate 5,000 student records
   python src/dataset_generator.py

   # Train and compare classifiers (RF, DT, LR)
   python src/train_model.py

   # Run PEFT LoRA fine-tuning for the BERT resume classifier
   python src/train_bert_lora.py
   
   # Programmatically generate report.pdf document
   python src/generate_report_pdf.py
   ```

5. **Start Flask Server:**
   ```bash
   python app.py
   ```
   Open your browser and navigate to `http://127.0.0.1:5000` to interact with the system.

---

## API Reference
- `GET /` - Main index. Renders project objectives, details, and features.
- `GET /predict` / `POST /predict` - Submits scholastic inputs to obtain placement probability forecasts.
- `GET /resume` / `POST /resume` - Accepts PDF/DOCX file uploads, audits skills, and predicts candidate tracks.
- `GET /recommendations` - Computes roadmap steps, certifications, and recommended internships.
- `GET /dashboard` - Statistics panel with Chart.js plots tracking model trends.
- `GET /admin` - Administrator dashboard. Allows deleting test data and exporting logs.
- `POST /admin/train-ml` - Regulates tabular classifier pipelines.
- `POST /admin/train-bert` - Runs BERT-LoRA sequence classifier fine-tuning.
- `GET /admin/export` - Streams all SQLite predictions as a `.csv` file download.

---

## GitHub Deployment Instructions

1. **Create Repository:** Create a new public repository on GitHub named `placement-ai-system`.
2. **Git Initialization:** Run the following commands in the root of the project:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Capstone Complete System"
   git branch -M main
   git remote add origin https://github.com/your-username/placement-ai-system.git
   git push -u origin main
   ```
3. **Verify Deployment:** Check that all directories (static, templates, src, app.py) are uploaded successfully and that your README renders correctly on GitHub.
