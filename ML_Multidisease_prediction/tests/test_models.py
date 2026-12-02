import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_loader import load_all_models


def main():

    print("\nStarting model loading test...\n")

    models, errors = load_all_models()

    print("\n========== FINAL RESULT ==========")

    for disease, assets in models.items():

        print(f"\nDisease: {disease}")
        print(f"Model: {type(assets['model']).__name__}")
        print(f"Features: {len(assets['columns'])}")
        print(f"Classes: {assets['info'].get('classes')}")

    if errors:
        print("\nSome models could not be loaded.")
    else:
        print("\nAll seven models loaded successfully!")


if __name__ == "__main__":
    main()