from pathlib import Path
import joblib
import pickle
import json
import traceback

BASE_DIR = Path(__file__).resolve().parent
DIABETES_DIR = BASE_DIR / "diabetes"

files = [
    "best_model.pkl",
    "scaler.pkl",
    "columns.pkl",
    "model_info.json"
]

print("\n========== DIABETES FILE CHECK ==========")

for filename in files:
    path = DIABETES_DIR / filename
    print(f"\nFile: {filename}")
    print("Exists:", path.exists())

    if path.exists():
        print("Size:", path.stat().st_size, "bytes")

print("\n========== MODEL LOADING TEST ==========")

model_path = DIABETES_DIR / "best_model.pkl"

try:
    model = joblib.load(model_path)
    print("[SUCCESS] Model loaded using joblib")
    print("Model type:", type(model).__name__)

except Exception as e:
    print("[FAILED] joblib loading:", repr(e))
    traceback.print_exc()

    print("\nTrying standard pickle...")

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        print("[SUCCESS] Model loaded using pickle")
        print("Model type:", type(model).__name__)

    except Exception as e2:
        print("[FAILED] pickle loading:", repr(e2))

print("\n========== OTHER FILES TEST ==========")

for filename in ["scaler.pkl", "columns.pkl"]:
    try:
        obj = joblib.load(DIABETES_DIR / filename)
        print(f"[SUCCESS] {filename}:", type(obj).__name__)
    except Exception as e:
        print(f"[FAILED] {filename}:", repr(e))

try:
    with open(DIABETES_DIR / "model_info.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    print("[SUCCESS] model_info.json")
    print("Metadata:", info)
except Exception as e:
    print("[FAILED] model_info.json:", repr(e))