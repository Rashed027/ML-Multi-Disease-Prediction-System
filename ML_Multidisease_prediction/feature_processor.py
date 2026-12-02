
import numpy as np
import pandas as pd

from config import DISEASE_CONFIG
from model_loader import load_all_models


def process_features(disease_key, user_input, model_assets=None):

    # Check disease
    if disease_key not in DISEASE_CONFIG:
        raise ValueError(f"Unknown disease: {disease_key}")

    # Use the same model assets loaded by PredictionEngine.
    # Load models only if this function is called independently.
    if model_assets is None:
        loaded_models, failed_models = load_all_models()

        if disease_key not in loaded_models:
            error = failed_models.get(disease_key, "Unknown loading error")
            raise RuntimeError(
                f"Model not loaded for {disease_key}: {error}"
            )

        model_assets = loaded_models[disease_key]

    columns = list(model_assets["columns"])
    scaler = model_assets["scaler"]

    # Check input type
    if not isinstance(user_input, dict):
        raise TypeError("Input must be a dictionary.")

    # Check missing features
    missing_features = [
        col for col in columns if col not in user_input
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Check unexpected features
    extra_features = [
        col for col in user_input if col not in columns
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Preserve original training feature order
    input_data = {
        col: user_input[col] for col in columns
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=columns
    )

    # Convert features to numeric
    try:
        input_df = input_df.apply(
            pd.to_numeric,
            errors="raise"
        )
    except (ValueError, TypeError) as error:
        raise ValueError(
            "All input features must be numeric. "
            "Categorical values must use the same encoding "
            "as the training data."
        ) from error

    # Validate values
    input_array = input_df.to_numpy(dtype=float)

    if not np.isfinite(input_array).all():
        raise ValueError(
            "Input contains NaN or infinite values."
        )

    # Apply the saved scaler
    processed_array = scaler.transform(input_df)

    processed_array = np.asarray(
        processed_array,
        dtype=float
    )

    if processed_array.shape != (1, len(columns)):
        raise ValueError(
            f"Unexpected processed feature shape: "
            f"{processed_array.shape}"
        )

    if not np.isfinite(processed_array).all():
        raise ValueError(
            "Processed features contain NaN or infinite values."
        )

    processed_df = pd.DataFrame(
        processed_array,
        columns=columns
    )

    return {
        "original_input": input_df,
        "processed_input": processed_df
    }


if __name__ == "__main__":

    print("\nFEATURE PROCESSOR MODULE")
    print("=" * 55)

    loaded_models, failed_models = load_all_models()

    print(f"Successfully loaded models: {len(loaded_models)}")
    print(f"Failed models: {len(failed_models)}")

    for disease_key, assets in loaded_models.items():
        print(
            f"[SUCCESS] {disease_key}: "
            f"{len(assets['columns'])} features"
        )

    for disease_key, error in failed_models.items():
        print(f"[FAILED] {disease_key}: {error}")

    print("\nFeature processor initialized successfully.")
