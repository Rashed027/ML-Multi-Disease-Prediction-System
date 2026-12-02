
from config import DISEASE_CONFIG
from model_loader import load_all_models

print("\n========== PREPROCESSING INSPECTION ==========")

models, errors = load_all_models()

for disease_key, assets in models.items():

    print("\n" + "=" * 65)

    print("DISEASE:", DISEASE_CONFIG[disease_key]["name"])

    model = assets["model"]
    scaler = assets.get("scaler")
    columns = assets["columns"]

    print("\nMODEL TYPE:", type(model).__name__)

    print("FEATURE COUNT:", len(columns))

    print("MODEL EXPECTED FEATURES:",
          getattr(model, "n_features_in_", "Not Available"))

    print("\nSCALER INFORMATION:")

    if scaler is not None:

        print("Scaler Type:", type(scaler).__name__)

        print("Scaler Features:",
              getattr(scaler, "n_features_in_", "Not Available"))

    else:

        print("Scaler: None")

    print("\nMODEL CLASSES:")

    if hasattr(model, "classes_"):
        print(model.classes_)
    else:
        print("Not Available")

    print("\nMODEL INFO:")
    print(assets["info"])

print("\n========== INSPECTION COMPLETED ==========")
