
import numpy as np

from prediction_engine import PredictionEngine


def run_prediction_tests():

    print("\n========== SEVEN DISEASE PREDICTION TEST ==========")

    engine = PredictionEngine()

    successful = 0
    failed = 0

    for disease_key in engine.get_available_diseases():

        print("\n" + "=" * 60)
        print("DISEASE:", disease_key)

        try:
            assets = engine.models[disease_key]

            scaler = assets["scaler"]
            columns = list(assets["columns"])

            # Create a neutral technical test input
            if not hasattr(scaler, "mean_"):
                raise ValueError(
                    "Scaler does not contain mean_ values."
                )

            mean_values = np.asarray(
                scaler.mean_,
                dtype=float
            )

            if len(mean_values) != len(columns):
                raise ValueError(
                    "Scaler feature count does not match columns."
                )

            user_input = {
                feature: float(value)
                for feature, value in zip(
                    columns,
                    mean_values
                )
            }

            # Run prediction
            result = engine.predict(
                disease_key,
                user_input
            )

            print("[SUCCESS] Prediction completed")
            print("Disease:", result["disease"])
            print("Prediction:", result["prediction"])
            print("Predicted class:", result["prediction_label"])
            print("Confidence:", result["confidence"])
            print("Probabilities:", result["probability"])

            successful += 1

        except Exception as error:

            print("[FAILED]", str(error))
            failed += 1

    print("\n========== FINAL TEST SUMMARY ==========")
    print("Successful predictions:", successful)
    print("Failed predictions:", failed)
    print("Total models tested:", successful + failed)


if __name__ == "__main__":
    run_prediction_tests()
