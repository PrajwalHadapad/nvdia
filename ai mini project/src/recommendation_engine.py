import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
try:
    from utils import get_hardware_info
except ImportError:
    from src.utils import get_hardware_info

# Predefined career guidance mappings for rich, highly structure roadmaps
CAREER_MAPS = {
    "Software Engineer": {
        "certifications": [
            "AWS Certified Developer - Associate",
            "Oracle Certified Professional: Java SE Developer",
            "Google Professional Cloud Developer"
        ],
        "skills": ["Algorithms", "Data Structures", "System Design", "Docker", "Git", "REST APIs"],
        "internships": ["Backend Developer", "System Engineer", "Software Development Intern"],
        "roadmap": [
            "Master DSA basics (Trees, Graphs, DP) on platforms like LeetCode.",
            "Build 2-3 Full-stack projects utilizing Python/Go/Java for backend services.",
            "Learn database index tuning and write highly optimized SQL queries.",
            "Understand CI/CD pipelines and learn Docker for containerizing services.",
            "Apply for Backend or Software engineering internships in startups and tech companies."
        ]
    },
    "Data Scientist": {
        "certifications": [
            "Microsoft Certified: Azure Data Scientist Associate",
            "TensorFlow Developer Certificate",
            "Google Professional Data Engineer"
        ],
        "skills": ["Machine Learning", "Deep Learning", "SQL", "Pandas & Numpy", "Probability & Statistics", "PyTorch"],
        "internships": ["Data Science Intern", "Machine Learning Analyst", "Quantitative Intern"],
        "roadmap": [
            "Solidify foundation in Statistics, Linear Algebra, and Calculus.",
            "Learn Python data libraries (Pandas, Numpy, Matplotlib, Seaborn) inside out.",
            "Build end-to-end Machine Learning pipelines from cleaning to prediction using Scikit-Learn.",
            "Understand Deep Learning concepts and train custom neural networks in PyTorch or TensorFlow.",
            "Work on portfolio projects using real datasets from Kaggle and host them on GitHub.",
            "Practice writing complex analytical SQL queries."
        ]
    },
    "Web Developer": {
        "certifications": [
            "Meta Front-End Developer Professional Certificate",
            "AWS Certified Cloud Practitioner",
            "MongoDB Certified Developer Associate"
        ],
        "skills": ["React/Vue", "Node.js/Express", "HTML5 & CSS3", "Modern JavaScript", "MongoDB/PostgreSQL", "Tailwind CSS"],
        "internships": ["Frontend Intern", "Full Stack Developer Intern", "MERN Stack Intern"],
        "roadmap": [
            "Master HTML5 semantic layout, CSS3 responsive grid/flexbox, and JavaScript (ES6+).",
            "Learn a modern frontend framework like React, Vue, or Angular.",
            "Build backend REST APIs using Node.js and Express or Python (Flask/Django).",
            "Learn relational (PostgreSQL) and non-relational (MongoDB) databases.",
            "Build 2 high-quality responsive MERN or full-stack web applications.",
            "Host your applications on Vercel, Netlify, or AWS, and publish code on GitHub."
        ]
    },
    "DevOps Engineer": {
        "certifications": [
            "AWS Certified DevOps Engineer - Professional",
            "Certified Kubernetes Administrator (CKA)",
            "HashiCorp Certified: Terraform Associate"
        ],
        "skills": ["Kubernetes", "Docker", "Terraform", "CI/CD (Jenkins/GitHub Actions)", "Linux/Bash", "AWS Cloud"],
        "internships": ["Cloud Support Intern", "Site Reliability Engineering (SRE) Intern", "DevOps Intern"],
        "roadmap": [
            "Become comfortable with the Linux command line and write bash scripts.",
            "Understand Networking concepts, DNS, load balancers, and security layers.",
            "Learn to containerize applications using Docker and orchestrate them with Kubernetes.",
            "Study Infrastructure as Code (IaC) using Terraform.",
            "Design CI/CD pipelines to automate testing and application deployments.",
            "Gain practical experience with a cloud provider (AWS, Azure, or GCP)."
        ]
    }
}

class CareerRecommendationEngine:
    def __init__(self):
        self.generator = None
        self.is_gpt_loaded = False
        
        # Lazy model loading
        # To avoid blocking application startup, we load the generator only when needed
        
    def _load_model(self):
        """Loads a lightweight HF model (distilgpt2) for text generation."""
        if self.is_gpt_loaded:
            return
            
        print("Loading Hugging Face Text Generation Pipeline (distilgpt2)...")
        try:
            hw = get_hardware_info()
            device_id = 0 if hw["is_gpu"] else -1
            
            # Use 'distilgpt2' - highly optimized, small, fast download and run
            self.generator = pipeline(
                "text-generation", 
                model="distilgpt2", 
                device=device_id
            )
            self.is_gpt_loaded = True
            print("Hugging Face Recommendation generator loaded successfully.")
        except Exception as e:
            print(f"Error loading Hugging Face generator: {e}. Using rule-based fallback system.")
            self.generator = None

    def generate_recommendations(self, domain, student_name, skills=None, cgpa=8.0):
        """Generates dynamic career guidance utilizing HF GPT-2 and structured maps."""
        # 1. Look up base structured recommendations
        target_domain = domain if domain in CAREER_MAPS else "Software Engineer"
        career_details = CAREER_MAPS[target_domain]
        
        # 2. Compile dynamic guidance prompt and generate text
        guidance = ""
        skills_str = ", ".join(skills) if skills else "General technical skills"
        
        # Try Hugging Face pipeline
        self._load_model()
        if self.is_gpt_loaded and self.generator:
            try:
                prompt = (
                    f"Student {student_name} wants to become a {target_domain}. "
                    f"Their skills include {skills_str} and CGPA is {cgpa}. "
                    f"Here is direct professional career advice for them: "
                )
                print(f"Generating career advice text via GPT-2...")
                results = self.generator(
                    prompt, 
                    max_new_tokens=80, 
                    num_return_sequences=1, 
                    temperature=0.7,
                    pad_token_id=50256 # standard GPT-2 pad token
                )
                generated_text = results[0]['generated_text']
                # Clean up the output to return only the advice portion
                if prompt in generated_text:
                    guidance = generated_text.replace(prompt, "").strip()
                else:
                    guidance = generated_text.strip()
            except Exception as e:
                print(f"Error generating recommendation: {e}. Utilizing fallback advice.")
                
        # 3. Fallback advice if GPT-2 fails or returns empty
        if not guidance:
            if cgpa >= 8.5:
                acad_text = "excellent academic standing (CGPA: " + str(cgpa) + "). Focus on advanced research, high-end technical design, and core product placements."
            elif cgpa >= 7.0:
                acad_text = f"good academic standing (CGPA: {cgpa}). Strengthen your practical execution, build dynamic full-stack projects, and work on coding problems."
            else:
                acad_text = f"an acceptable academic standing (CGPA: {cgpa}). Prioritize increasing your GPA, certifications, and project quantities to balance your academic profile."
                
            guidance = (
                f"You have chosen to pursue a career as a {target_domain}. Given your {acad_text} "
                f"Your skill set currently includes: {skills_str}. "
                f"To transition into a premier {target_domain} position, you should bridge any skill gaps "
                f"by focusing on infrastructure, architectural practices, and design patterns specific to this sector."
            )
            
        return {
            "student_name": student_name,
            "target_domain": target_domain,
            "guidance": guidance,
            "certifications": career_details["certifications"],
            "skills": career_details["skills"],
            "internships": career_details["internships"],
            "roadmap": career_details["roadmap"]
        }
