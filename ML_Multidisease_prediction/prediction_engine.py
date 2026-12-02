
import numpy as np
import pandas as pd

from model_loader import load_all_models
from config import DISEASE_CONFIG
from feature_processor import process_features


class PredictionEngine:

    def __init__(self):

        print("\nLoading prediction models...")

        self.models, self.errors = load_all_models()

        if self.errors:
            print("\nModel Loading Errors:")

            for disease, error in self.errors.items():
                print(f"{disease}: {error}")

        print("\nPrediction Engine Initialized.")

    # ========================================================
    # AVAILABLE DISEASES
    # ========================================================

    def get_available_diseases(self):
        return list(self.models.keys())

    # ========================================================
    # GET DISEASE FEATURES
    # ========================================================

    def get_features(self, disease_key):

        if disease_key not in self.models:
            raise ValueError(
                f"Model not available: {disease_key}"
            )

        return list(self.models[disease_key]["columns"])

    # ========================================================
    # GET CLASS LABEL
    # ========================================================

    def get_class_label(
        self,
        disease_key,
        prediction,
        model_classes
    ):

        info = self.models[disease_key]["info"]

        class_names = (
            info.get("classes")
            or info.get("class_names")
            or info.get("target_names")
            or info.get("labels")
        )

        if isinstance(class_names, list):

            try:
                index = list(model_classes).index(prediction)

                if len(class_names) == len(model_classes):
                    return str(class_names[index])

            except ValueError:
                pass

        return str(prediction)

    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(self, disease_key, input_data):

        if disease_key not in self.models:
            raise ValueError(
                f"Model not found for disease: {disease_key}"
            )

        # Convert DataFrame into dictionary
        if isinstance(input_data, pd.DataFrame):

            if len(input_data) != 1:
                raise ValueError(
                    "Input DataFrame must contain exactly one row."
                )

            input_data = input_data.iloc[0].to_dict()

        if not isinstance(input_data, dict):
            raise TypeError(
                "Input must be a dictionary or pandas DataFrame."
            )

        # Get model assets
        assets = self.models[disease_key]

        model = assets["model"]
        model_info = assets["info"]

        # Process features using the SAME loaded model assets
        processed = process_features(
            disease_key,
            input_data,
            model_assets=assets
        )

        input_df = processed["original_input"]
        processed_input = processed["processed_input"]

        model_classes = getattr(
            model,
            "classes_",
            None
        )

        if model_classes is None:
            raise RuntimeError(
                f"Model classes unavailable: {disease_key}"
            )

        model_classes = np.asarray(model_classes)

        # ====================================================
        # PREDICTION
        # ====================================================

        probabilities = None
        threshold_used = None

        if hasattr(model, "predict_proba"):

            probability_array = np.asarray(
                model.predict_proba(processed_input)[0],
                dtype=float
            )

            if (
                len(probability_array) != len(model_classes)
                or not np.isfinite(probability_array).all()
            ):
                raise ValueError(
                    "Invalid probability output."
                )

            if np.any(probability_array < 0):
                raise ValueError(
                    "Model returned negative probabilities."
                )

            if not np.isclose(
                probability_array.sum(),
                1.0,
                atol=1e-5
            ):
                raise ValueError(
                    "Model probabilities do not sum to 1."
                )

            probabilities = {
                self.get_class_label(
                    disease_key,
                    label,
                    model_classes
                ): float(probability)

                for label, probability in zip(
                    model_classes,
                    probability_array
                )
            }

            # Multiclass prediction
            if len(model_classes) > 2:

                prediction = model_classes[
                    np.argmax(probability_array)
                ]

            # Binary prediction
            else:

                threshold = model_info.get("threshold")

                if threshold is not None:

                    threshold = float(threshold)

                    if not 0 <= threshold <= 1:
                        raise ValueError(
                            f"Invalid threshold: {threshold}"
                        )

                    positive_probability = probability_array[1]

                    if positive_probability >= threshold:
                        prediction = model_classes[1]
                    else:
                        prediction = model_classes[0]

                    threshold_used = threshold

                else:

                    prediction = model_classes[
                        np.argmax(probability_array)
                    ]

        else:

            prediction = model.predict(
                processed_input
            )[0]

        # ====================================================
        # RESULT
        # ====================================================

        prediction_label = self.get_class_label(
            disease_key,
            prediction,
            model_classes
        )

        confidence = None

        if probabilities is not None:
            confidence = probabilities.get(
                prediction_label
            )

        # Numerical array for XAI
        processed_array = processed_input.to_numpy(
            dtype=float
        )

        return {

            "disease": DISEASE_CONFIG[disease_key]["name"],

            "prediction": str(prediction),

            "prediction_label": prediction_label,

            "probability": probabilities,

            "confidence": confidence,

            "threshold_used": threshold_used,

            "input_features": input_df.to_dict(
                orient="records"
            )[0],

            # Human-readable feature dictionary
            "processed_features": processed_input.to_dict(
                orient="records"
            )[0],

            # Numerical input for SHAP
            "processed_input": processed_array,

            # Original training feature order
            "feature_names": list(
                processed_input.columns
            )
        }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    engine = PredictionEngine()

    print("\n========== AVAILABLE DISEASES ==========")

    for disease in engine.get_available_diseases():

        print("\nDisease:", disease)

        features = engine.get_features(disease)

        print("Feature Count:", len(features))
        print("Features:", features)

    print("\nPrediction engine initialized successfully.")
