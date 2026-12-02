
from config import DISEASE_CONFIG
from model_loader import load_all_models

print("\n========== DISEASE FEATURE INSPECTION ==========")

models, errors = load_all_models()

for disease_key, assets in models.items():

    print("\n" + "=" * 60)
    print("DISEASE:", DISEASE_CONFIG[disease_key]["name"])

    print("\nMODEL:", type(assets["model"]).__name__)

    print("\nFEATURE COUNT:", len(assets["columns"]))

    print("\nFEATURE NAMES:")

    for i, feature in enumerate(assets["columns"], 1):
        print(f"{i}. {feature}")

    print("\nSCALER:", type(assets["scaler"]).__name__)

    print("PREDICT SUPPORT:",
          hasattr(assets["model"], "predict"))

    print("PROBABILITY SUPPORT:",
          hasattr(assets["model"], "predict_proba"))

    print("\nMODEL INFO:")
    print(assets["info"])

print("\n========== INSPECTION COMPLETED ==========")
