import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless mode for matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, 
    confusion_matrix, roc_curve
)

try:
    from utils import DATASET_PATH, MODEL_PATH, IMAGE_DIR
    from preprocess import StudentDataPreprocessor
except ImportError:
    from src.utils import DATASET_PATH, MODEL_PATH, IMAGE_DIR
    from src.preprocess import StudentDataPreprocessor

def train_and_evaluate_models():
    """Loads the placement dataset, trains multiple classifiers, compares them, and saves the best model."""
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Please run dataset_generator.py first.")

    # 1. Load raw dataset
    df = pd.read_csv(DATASET_PATH)
    
    # Generate correlation heatmap of raw features
    generate_correlation_heatmap(df)
    
    # 2. Preprocess data
    preprocessor = StudentDataPreprocessor()
    X, y = preprocessor.fit_transform(df)
    
    # 3. Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Define models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = {}
    best_accuracy = 0.0
    best_model_name = None
    best_model = None
    
    # 4. Train and evaluate
    for name, model in models.items():
        print(f"Training {name} Model...")
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1_Score': f1,
            'ROC_AUC': auc,
            'Model_Object': model
        }
        
        print(f" - Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        
        # Select best model based on Accuracy
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model

    print(f"\nBest Performing Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
    
    # 5. Save best model object
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({
            'model_name': best_model_name,
            'model': best_model,
            'metrics': {k: v for k, v in results[best_model_name].items() if k != 'Model_Object'}
        }, f)
    print(f"Best model ({best_model_name}) saved to {MODEL_PATH}")
    
    # Save model performance summary CSV
    summary_df = pd.DataFrame(results).T.drop(columns=['Model_Object'])
    summary_df.to_csv(os.path.join(os.path.dirname(MODEL_PATH), "model_comparison.csv"))
    
    # 6. Generate final plots using the best model and preprocessed data
    y_test_pred = best_model.predict(X_test)
    y_test_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else y_test_pred
    
    generate_confusion_matrix(y_test, y_test_pred, best_model_name)
    generate_feature_importance(best_model, preprocessor.feature_columns, best_model_name)
    
    return results

def generate_correlation_heatmap(df):
    """Generates and saves a correlation heatmap for raw dataset features."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap of Student Placement Features')
    plt.tight_layout()
    os.makedirs(IMAGE_DIR, exist_ok=True)
    heatmap_path = os.path.join(IMAGE_DIR, 'correlation_heatmap.png')
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    print(f"Saved correlation heatmap to {heatmap_path}")

def generate_confusion_matrix(y_true, y_pred, model_name):
    """Generates and saves confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Placed', 'Placed'],
                yticklabels=['Not Placed', 'Placed'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    cm_path = os.path.join(IMAGE_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

def generate_feature_importance(model, feature_names, model_name):
    """Generates and saves feature importance or coefficients plot."""
    plt.figure(figsize=(8, 6))
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = importances[indices]
        
        sns.barplot(x=sorted_importances, y=sorted_features, palette='viridis')
        plt.xlabel('Importance Value')
        plt.title(f'Feature Importance - {model_name}')
    elif hasattr(model, 'coef_'):
        coefs = model.coef_[0]
        indices = np.argsort(np.abs(coefs))[::-1]
        sorted_features = [feature_names[i] for i in indices]
        sorted_coefs = coefs[indices]
        
        sns.barplot(x=sorted_coefs, y=sorted_features, palette='coolwarm')
        plt.xlabel('Coefficient Value (Sign indicates direction)')
        plt.title(f'Feature Coefficients - {model_name}')
    else:
        # Fallback empty plot
        plt.text(0.5, 0.5, "Feature importance not available for this model", ha='center', va='center')
        
    plt.tight_layout()
    fi_path = os.path.join(IMAGE_DIR, 'feature_importance.png')
    plt.savefig(fi_path, dpi=150)
    plt.close()
    print(f"Saved feature importance plot to {fi_path}")

if __name__ == '__main__':
    train_and_evaluate_models()
