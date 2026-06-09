import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType
try:
    from utils import BERT_MODEL_DIR, LORA_ADAPTER_DIR, get_hardware_info
except ImportError:
    from src.utils import BERT_MODEL_DIR, LORA_ADAPTER_DIR, get_hardware_info

# Sample resume text datasets categorized into career paths
# 0: Software Engineer, 1: Data Scientist, 2: Web Developer, 3: DevOps Engineer
TRAIN_DATA = [
    # Software Engineer (0)
    ("Experienced software engineer with proficiency in Java, Python, C++, and object-oriented design. Developed microservices architecture and backend APIs.", 0),
    ("Software developer building scalable desktop applications and high-performance system software in C++ and Rust. Passionate about algorithms and data structures.", 0),
    ("Backend software engineer specializing in distributed systems, RESTful APIs, and database optimization. Proficient in Go and Python.", 0),
    
    # Data Scientist (1)
    ("Data scientist with expertise in machine learning, statistics, deep learning, and predictive modeling. Proficient in SQL, Python, R, and Pandas.", 1),
    ("Machine learning engineer specializing in NLP, computer vision, PyTorch, and TensorFlow. Experienced in deploying models in cloud environments.", 1),
    ("Quantitative analyst and data analyst with background in statistics, data cleaning, and data visualization using Tableau and PowerBI.", 1),
    
    # Web Developer (2)
    ("Full stack web developer specialized in frontend and backend technologies. Proficient in React, Node.js, HTML, CSS, JavaScript, and MongoDB.", 2),
    ("Frontend developer with 3 years of experience building responsive websites with Bootstrap, Tailwind CSS, VueJS, and React.", 2),
    ("UI/UX and Web designer specializing in HTML5, CSS3, modern JavaScript, and building accessible, mobile-first web applications.", 2),
    
    # DevOps Engineer (3)
    ("DevOps engineer with extensive experience in CI/CD pipelines, Docker, Kubernetes, AWS, Terraform, and system administration.", 3),
    ("Cloud infrastructure engineer focused on automation, infrastructure as code, AWS cloud practitioner, Jenkins, and shell scripting.", 3),
    ("System administrator and DevOps developer specializing in Linux servers, Ansible, Docker containers, and cloud monitoring tools.", 3)
]

# Label mapping
LABEL_MAP = {
    0: "Software Engineer",
    1: "Data Scientist",
    2: "Web Developer",
    3: "DevOps Engineer"
}

class ResumeDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, label = self.data[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def run_lora_fine_tuning():
    """Fine-tunes a base BERT model using LoRA and saves the adapter weights."""
    print("=" * 60)
    print("STARTING PEFT LORA FINE-TUNING FOR RESUME CLASSIFICATION")
    print("=" * 60)
    
    hw_info = get_hardware_info()
    device = torch.device(hw_info['device'])
    print(f"Hardware Detected: {hw_info['device_name']} ({hw_info['mode_text']})")
    
    # Define model name
    # We use a very small bert model 'prajjwal1/bert-tiny' to make training extremely fast on CPU
    # This is a real BERT model on Hugging Face hub, but super lightweight (approx 17MB)
    # This ensures it trains in < 10 seconds and consumes almost no memory
    base_model_name = "google/bert_uncased_L-2_H-128_A-2"
    
    print(f"Loading Base Model and Tokenizer: '{base_model_name}'...")
    tokenizer = BertTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, 
        num_labels=len(LABEL_MAP)
    )
    
    # Define LoRA Configuration
    print("Configuring LoRA (PEFT)...")
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"]  # For BERT, attention weights
    )
    
    # Create PEFT Model
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()
    model.to(device)
    
    # Prepare Dataloader
    dataset = ResumeDataset(TRAIN_DATA, tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Training settings
    optimizer = AdamW(model.parameters(), lr=1e-3)
    epochs = 3
    
    print(f"Training PEFT LoRA model for {epochs} epochs...")
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f}")
        
    print(f"Saving PEFT adapter weights to {LORA_ADAPTER_DIR}...")
    model.save_pretrained(LORA_ADAPTER_DIR)
    
    # Save the base model as well for complete local inference
    print(f"Saving Base Model configuration and tokenizer to {BERT_MODEL_DIR}...")
    tokenizer.save_pretrained(BERT_MODEL_DIR)
    base_model.save_pretrained(BERT_MODEL_DIR)
    
    print("PEFT LoRA Fine-Tuning completed successfully!")
    print("=" * 60)

if __name__ == '__main__':
    run_lora_fine_tuning()
