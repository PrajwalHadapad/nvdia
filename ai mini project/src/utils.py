import os
import torch

# Automatically detect hardware compatibility
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

def get_hardware_info():
    """Returns a dictionary containing hardware environment information."""
    is_gpu = torch.cuda.is_available()
    return {
        "device": str(device),
        "device_name": device_name,
        "is_gpu": is_gpu,
        "mode_text": "GPU Mode Active" if is_gpu else "CPU Mode Active",
        "badge_class": "bg-success" if is_gpu else "bg-warning text-dark"
    }

def ensure_directories():
    """Ensure all required project directories exist."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = [
        os.path.join(base_dir, "dataset"),
        os.path.join(base_dir, "uploads"),
        os.path.join(base_dir, "models"),
        os.path.join(base_dir, "models", "bert_model"),
        os.path.join(base_dir, "models", "lora_adapter"),
        os.path.join(base_dir, "static", "css"),
        os.path.join(base_dir, "static", "js"),
        os.path.join(base_dir, "static", "images"),
        os.path.join(base_dir, "templates"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return base_dir

# Initialize directories on import
BASE_DIR = ensure_directories()
DATABASE_PATH = os.path.join(BASE_DIR, "database.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "placement_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "placement_model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.pkl")
BERT_MODEL_DIR = os.path.join(BASE_DIR, "models", "bert_model")
LORA_ADAPTER_DIR = os.path.join(BASE_DIR, "models", "lora_adapter")
IMAGE_DIR = os.path.join(BASE_DIR, "static", "images")
