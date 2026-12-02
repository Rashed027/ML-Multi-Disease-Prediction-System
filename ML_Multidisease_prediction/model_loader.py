
import json
import joblib

from config import DISEASE_CONFIG, get_disease_path
from xgboost import XGBClassifier

# ==========================================
# LOAD ONE DISEASE MODEL
# ==========================================

def load_disease_model(disease_key):

    if disease_key not in DISEASE_CONFIG:
        raise ValueError(f"Unknown disease: {disease_key}")

    paths = get_disease_path(disease_key)

    # Check required files
    required_files = [
        "model",
        "scaler",
        "columns",
        "info"
    ]

    for file_name in required_files:

        file_path = paths[file_name]

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

    try:

        # Load trained ML model
        if disease_key == "diabetes":
              model = XGBClassifier()
              model.load_model(str(paths["folder"] / "best_model.json"))
        else:
              model = joblib.load(paths["model"])
        # Load scaler
        scaler = joblib.load(paths["scaler"])

        # Load feature columns
        columns = joblib.load(paths["columns"])

        # Load model information
        with open(paths["info"], "r", encoding="utf-8") as file:
            model_info = json.load(file)

        # Validate feature count
        expected_features = model_info.get("n_features")

        if expected_features is not None:
            if len(columns) != expected_features:
                raise ValueError(
                    f"Feature mismatch for {disease_key}: "
                    f"Expected {expected_features}, "
                    f"but found {len(columns)}"
                )

        return {
            "model": model,
            "scaler": scaler,
            "columns": columns,
            "info": model_info
        }

    except Exception as e:

        raise RuntimeError(
            f"Failed to load {disease_key}: {str(e)}"
        ) from e


# ==========================================
# LOAD ALL DISEASE MODELS
# ==========================================

def load_all_models():

    loaded_models = {}
    failed_models = {}

    for disease_key in DISEASE_CONFIG:

        try:

            assets = load_disease_model(disease_key)

            loaded_models[disease_key] = assets

            print(
                f"[SUCCESS] {DISEASE_CONFIG[disease_key]['name']} loaded"
            )

        except Exception as e:

            failed_models[disease_key] = str(e)

            print(
                f"[FAILED] {DISEASE_CONFIG[disease_key]['name']}: {e}"
            )

    print("\n========== MODEL LOADING SUMMARY ==========")

    print(f"Successfully loaded: {len(loaded_models)}")
    print(f"Failed models: {len(failed_models)}")

    if failed_models:
        print("\nFailed model details:")

        for disease, error in failed_models.items():
            print(f"{disease}: {error}")

    return loaded_models, failed_models
