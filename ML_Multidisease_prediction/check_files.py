
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

diseases = [
    "breast_cancer",
    "diabetes",
    "heart_disease",
    "hepatitis",
    "kidney_disease",
    "lung_cancer",
    "stroke"
]

required_files = [
    "best_model.pkl",
    "scaler.pkl",
    "columns.pkl",
    "model_info.json"
]

print("\nPROJECT DIRECTORY:", BASE_DIR)

for disease in diseases:

    folder = BASE_DIR / disease

    print("\n" + "=" * 50)
    print("DISEASE:", disease)
    print("FOLDER EXISTS:", folder.exists())

    if folder.exists():

        print("\nACTUAL FILES:")

        for file in folder.rglob("*"):
            if file.is_file():
                print("  ", file.relative_to(BASE_DIR))

        print("\nREQUIRED FILE CHECK:")

        for filename in required_files:

            matches = list(folder.rglob(filename))

            if matches:
                print("[FOUND]", filename, "->", matches[0])
            else:
                print("[MISSING]", filename)

    else:
        print("[FOLDER NOT FOUND]")
