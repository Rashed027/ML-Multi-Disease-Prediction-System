
from model_loader import load_all_models

def audit_models():

    models, errors = load_all_models()

    print("\n========== MODEL METADATA AUDIT ==========")

    for disease_key, assets in models.items():

        model = assets["model"]
        scaler = assets["scaler"]
        info = assets["info"]

        print("\n" + "=" * 55)
        print("DISEASE:", disease_key)

        print("Model:", type(model).__name__)
        print("Scaler:", type(scaler).__name__)

        print("Feature Count:", len(assets["columns"]))

        print("Model Classes:", getattr(model, "classes_", "N/A"))

        print("Threshold:", info.get("threshold", "Not defined"))

        print("Info Classes:", info.get("classes", "Not defined"))

        print("Scaler Feature Count:",
              getattr(scaler, "n_features_in_", "N/A"))

        print("Model Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")

    print("\n========== AUDIT SUMMARY ==========")
    print("Loaded:", len(models))
    print("Failed:", len(errors))


if __name__ == "__main__":
    audit_models()
