import os
import re
import torch
from pypdf import PdfReader
import docx
from transformers import BertTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
try:
    from utils import get_hardware_info, BERT_MODEL_DIR, LORA_ADAPTER_DIR
except ImportError:
    from src.utils import get_hardware_info, BERT_MODEL_DIR, LORA_ADAPTER_DIR

# Define industry-standard skills dictionaries for comparison
SKILLS_DICTIONARY = {
    "Software Engineer": [
        "python", "java", "c++", "data structures", "algorithms", "software engineering", 
        "git", "rest api", "sql", "postgresql", "docker", "kubernetes", "microservices", "rust", "go"
    ],
    "Data Scientist": [
        "python", "machine learning", "deep learning", "nlp", "computer vision", "statistics", 
        "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "sql", "data analysis", 
        "tableau", "power bi", "data visualization", "r"
    ],
    "Web Developer": [
        "javascript", "html", "css", "react", "angular", "vue.js", "node.js", "express.js", 
        "mongodb", "bootstrap", "tailwind css", "typescript", "django", "flask", "web development"
    ],
    "DevOps Engineer": [
        "docker", "kubernetes", "aws", "azure", "ci/cd", "jenkins", "terraform", "ansible", 
        "linux", "bash", "shell scripting", "git", "prometheus", "grafana", "cloud computing"
    ]
}

def extract_text_from_pdf(pdf_path):
    """Extracts text content from a PDF file."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return ""

def extract_text_from_docx(docx_path):
    """Extracts text content from a DOCX file."""
    try:
        doc = docx.Document(docx_path)
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
                text += "\n"
        return text
    except Exception as e:
        print(f"Error reading DOCX {docx_path}: {e}")
        return ""

def clean_text(text):
    """Cleans and standardizes raw text."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

class ResumeAnalyzer:
    def __init__(self):
        hw_info = get_hardware_info()
        self.device = torch.device(hw_info['device'])
        self.tokenizer = None
        self.model = None
        self.is_dl_active = False
        
        # Load BERT + LoRA model
        self.load_model()
        
    def load_model(self):
        """Loads base BERT and Peft LoRA adapter, falls back to CPU/base or graceful dummy if not trained yet."""
        try:
            if os.path.exists(LORA_ADAPTER_DIR) and os.path.exists(BERT_MODEL_DIR):
                print(f"Loading LoRA fine-tuned model from {LORA_ADAPTER_DIR}...")
                self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_DIR)
                base_model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
                self.model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR)
                self.model.to(self.device)
                self.model.eval()
                self.is_dl_active = True
                print("BERT + LoRA Model loaded successfully for resume analysis.")
            else:
                print("LoRA adapter weights not found. Fine-tuning must be run. DL classification runs in fallback mode.")
        except Exception as e:
            print(f"Error loading BERT model: {e}. Resume analyzer will use smart heuristic NLP classifiers.")

    def classify_resume_domain(self, text):
        """Classifies the resume into one of the 4 domains using BERT/LoRA or heuristics."""
        domains = ["Software Engineer", "Data Scientist", "Web Developer", "DevOps Engineer"]
        
        if self.is_dl_active and self.tokenizer and self.model:
            try:
                inputs = self.tokenizer(
                    text,
                    truncation=True,
                    padding="max_length",
                    max_length=128,
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    predicted_class_id = torch.argmax(logits, dim=1).item()
                
                predicted_domain = domains[predicted_class_id]
                print(f"BERT-LoRA classification result: {predicted_domain}")
                return predicted_domain
            except Exception as e:
                print(f"Error during deep learning inference: {e}. Falling back to keyword classification.")

        # Fallback Heuristic Classifier (Frequency matching of domain key skills)
        cleaned_text = clean_text(text)
        max_matches = -1
        best_domain = "Software Engineer" # default
        
        for domain, skills in SKILLS_DICTIONARY.items():
            matches = 0
            for skill in skills:
                # simple word boundary check for skills
                if re.search(r'\b' + re.escape(skill) + r'\b', cleaned_text):
                    matches += 1
            if matches > max_matches:
                max_matches = matches
                best_domain = domain
                
        print(f"Heuristic NLP classification result: {best_domain} ({max_matches} matches)")
        return best_domain

    def analyze_resume(self, file_path):
        """Main analysis function that accepts a file path, extracts text, performs NLP/BERT analysis, and scores."""
        # 1. Extract text based on file format
        _, ext = os.path.splitext(file_path.lower())
        if ext == '.pdf':
            raw_text = extract_text_from_pdf(file_path)
        elif ext in ['.docx', '.doc']:
            raw_text = extract_text_from_docx(file_path)
        else:
            raise ValueError("Unsupported file format. Please upload PDF or DOCX.")
            
        if not raw_text.strip():
            # Return a default empty analysis structure
            return {
                "success": False,
                "error": "Could not extract text from the document. Please verify it is not scanned/empty."
            }
            
        cleaned = clean_text(raw_text)
        
        # 2. Classify domain using BERT LoRA / Heuristics
        predicted_domain = self.classify_resume_domain(raw_text)
        
        # 3. Skills extraction
        extracted_skills = []
        all_skills = []
        for domain, skills in SKILLS_DICTIONARY.items():
            all_skills.extend(skills)
        all_skills = list(set(all_skills)) # unique list of all skills across domains
        
        for skill in all_skills:
            if re.search(r'\b' + re.escape(skill) + r'\b', cleaned):
                extracted_skills.append(skill)
                
        # 4. Identify missing skills
        target_skills = SKILLS_DICTIONARY[predicted_domain]
        missing_skills = [s for s in target_skills if s not in extracted_skills]
        
        # 5. Analyze quality and structure
        has_email = bool(re.search(r'[\w\.-]+@[\w\.-]+\.\w+', raw_text))
        has_phone = bool(re.search(r'\b\d{10}\b|\b\d{3}[-.\s]??\d{3}[-.\s]??\d{4}\b', raw_text))
        
        sections = {
            "education": ["education", "degree", "university", "college", "gpa"],
            "experience": ["experience", "work history", "employment", "internship", "professional experience"],
            "projects": ["project", "academic projects", "personal projects"],
            "skills": ["skills", "technical skills", "expertise", "competencies"]
        }
        
        found_sections = []
        for sec_name, keywords in sections.items():
            for kw in keywords:
                if kw in cleaned:
                    found_sections.append(sec_name)
                    break
        
        # Calculate Resume Strength Score out of 100
        score = 0
        improvements = []
        
        # Section 1: Contact Details (Max 20 pts)
        if has_email: score += 10
        else: improvements.append("Add your email address for professional correspondence.")
            
        if has_phone: score += 10
        else: improvements.append("Add a valid phone number so recruiters can reach you.")
        
        # Section 2: Core Resume Structure (Max 30 pts)
        struct_score = len(found_sections) * 7.5
        score += struct_score
        missing_sections = [s for s in sections.keys() if s not in found_sections]
        for s in missing_sections:
            improvements.append(f"Add a distinct '{s.capitalize()}' section to format your resume professionally.")
            
        # Section 3: Word Count & Quality (Max 20 pts)
        words = len(raw_text.split())
        if 200 <= words <= 800:
            score += 20
        elif words > 800:
            score += 12
            improvements.append("Shorten your resume text to make it more concise (optimal length: 200-800 words).")
        else:
            score += 8
            improvements.append("Elaborate on your roles, projects, and coursework to increase resume length.")
            
        # Section 4: Skills match (Max 30 pts)
        matched_target_skills = [s for s in target_skills if s in extracted_skills]
        if target_skills:
            skill_match_ratio = len(matched_target_skills) / len(target_skills)
            skill_score = skill_match_ratio * 30
            score += skill_score
        else:
            skill_score = 0
            
        if len(missing_skills) > 0:
            improvements.append(f"Targeting a {predicted_domain} role? Focus on learning: {', '.join(missing_skills[:4])}.")
            
        final_score = min(int(round(score)), 100)
        
        return {
            "success": True,
            "domain": predicted_domain,
            "extracted_skills": [s.title() for s in extracted_skills],
            "missing_skills": [s.title() for s in missing_skills],
            "score": final_score,
            "improvements": improvements,
            "word_count": words,
            "has_contact": has_email or has_phone
        }
