
from pathlib import Path

# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# OLLAMA CONFIGURATION
# ==========================================

LLM_CONFIG = {
    "model": "llama3.2:3b",
    "base_url": "http://127.0.0.1:11434/api/chat",
    "timeout": 240
}


# ==========================================
# DISEASE MODEL CONFIGURATION
# ==========================================

DISEASE_CONFIG = {

    "breast_cancer": {
        "name": "Breast Cancer",
        "folder": "breast_cancer",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "data.csv"
    },

    "diabetes": {
        "name": "Diabetes",
        "folder": "diabetes",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "diabetes.csv"
    },

    "heart_disease": {
        "name": "Heart Disease",
        "folder": "heart_disease",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "heart.csv"
    },

    "hepatitis": {
        "name": "Hepatitis C",
        "folder": "hepatitis",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "HepatitisCdata.csv"
    },

    "kidney_disease": {
        "name": "Kidney Disease",
        "folder": "kidney_disease",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "new_model.csv"
    },

    "lung_cancer": {
        "name": "Lung Cancer",
        "folder": "lung_cancer",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "survey lung cancer.csv"
    },

    "stroke": {
        "name": "Stroke",
        "folder": "stroke",
        "model": "best_model.pkl",
        "scaler": "scaler.pkl",
        "columns": "columns.pkl",
        "info": "model_info.json",
        "dataset": "healthcare-dataset-stroke-data.csv"
    }
}


# ==========================================
# GET DISEASE FILE PATH
# ==========================================

def get_disease_path(disease_key):

    if disease_key not in DISEASE_CONFIG:
        raise ValueError(
            f"Unknown disease: {disease_key}"
        )

    disease = DISEASE_CONFIG[disease_key]

    folder_path = BASE_DIR / disease["folder"]

    return {
        "folder": folder_path,
        "model": folder_path / disease["model"],
        "scaler": folder_path / disease["scaler"],
        "columns": folder_path / disease["columns"],
        "info": folder_path / disease["info"],
        "dataset": folder_path / disease["dataset"]
    }


# ==========================================
# GET ALL DISEASE NAMES
# ==========================================

def get_disease_names():

    return {
        key: value["name"]
        for key, value in DISEASE_CONFIG.items()
    }
