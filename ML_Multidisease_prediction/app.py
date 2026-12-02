
import streamlit as st
import pandas as pd
import numpy as np

from prediction_engine import PredictionEngine
from model_loader import load_all_models


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Multi-Disease Prediction System",
    page_icon="🩺",
    layout="wide"
)


# =========================================================
# 2. DISEASE CONFIGURATION
# =========================================================

DISEASE_NAMES = {
    "breast_cancer": "Breast Cancer",
    "diabetes": "Diabetes",
    "heart_disease": "Heart Disease",
    "hepatitis": "Hepatitis C / Liver Disease",
    "kidney_disease": "Chronic Kidney Disease",
    "lung_cancer": "Lung Cancer",
    "stroke": "Stroke"
}


# =========================================================
# 3. LOAD MODELS
# =========================================================

@st.cache_resource
def get_engine():
    return PredictionEngine()


@st.cache_resource
def get_model_assets():
    return load_all_models()


try:
    engine = get_engine()
    model_assets, model_errors = get_model_assets()

except Exception as e:
    st.error(
        f"Model initialization failed: {type(e).__name__}: {e}"
    )
    st.stop()


# =========================================================
# 4. SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "symptom_analysis": None,
    "symptom_text": "",
    "selected_disease": None,
    "prediction_result": None,
    "llm_explanation": None
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def normalize_candidates(analysis):

    if not isinstance(analysis, dict):
        return []

    data = analysis.get("data", analysis)

    if not isinstance(data, dict):
        return []

    candidates = (
        data.get("disease_categories")
        or data.get("candidates")
        or data.get("possible_diseases")
        or []
    )

    aliases = {
        "breast_cancer": "breast_cancer",
        "diabetes": "diabetes",
        "heart_disease": "heart_disease",
        "hepatitis": "hepatitis",
        "hepatitis_c": "hepatitis",
        "liver_disease": "hepatitis",
        "kidney_disease": "kidney_disease",
        "chronic_kidney_disease": "kidney_disease",
        "lung_cancer": "lung_cancer",
        "stroke": "stroke"
    }

    valid = []

    for item in candidates:

        if isinstance(item, dict):

            item = (
                item.get("disease")
                or item.get("name")
                or item.get("category")
            )

        if not isinstance(item, str):
            continue

        key = item.strip().lower().replace(" ", "_")

        key = aliases.get(key)

        if key and key in DISEASE_NAMES and key not in valid:
            valid.append(key)

    return valid[:2]


def get_analysis_data(analysis):

    if not isinstance(analysis, dict):
        return {}

    data = analysis.get("data", analysis)

    if isinstance(data, dict):
        return data

    return {}


def get_prediction_label(result):

    return result.get(
        "prediction_label",
        str(result.get("prediction", "Unavailable"))
    )


def get_probability_dict(result):

    # PredictionEngine uses "probability"
    probabilities = result.get("probability")

    # Backward compatibility
    if probabilities is None:
        probabilities = result.get("probabilities")

    if isinstance(probabilities, dict):
        return probabilities

    return {}


# =========================================================
# 6. GET PROCESSED INPUT FOR SHAP
# =========================================================

def get_processed_array(result, columns):

    if not isinstance(result, dict):
        raise TypeError(
            "Prediction result must be a dictionary."
        )

    # Get numerical input
    processed = result.get("processed_input")

    # Fallback for older result format
    if processed is None:
        processed = result.get("processed_features")

    if processed is None:
        raise ValueError(
            "Processed input is missing from prediction result."
        )

    # Handle dictionary
    if isinstance(processed, dict):

        missing = [
            col for col in columns
            if col not in processed
        ]

        if missing:
            raise ValueError(
                f"Missing processed features: {missing}"
            )

        processed = [
            processed[col] for col in columns
        ]

    # Handle DataFrame
    elif isinstance(processed, pd.DataFrame):

        processed = processed[columns].to_numpy(dtype=float)

    # Handle Series
    elif isinstance(processed, pd.Series):

        processed = processed[columns].to_numpy(dtype=float)

    # Convert to NumPy
    array = np.asarray(
        processed,
        dtype=float
    )

    array = array.reshape(1, -1)

    if array.shape[1] != len(columns):

        raise ValueError(
            f"SHAP feature mismatch: received "
            f"{array.shape[1]} values, expected {len(columns)}."
        )

    if not np.isfinite(array).all():

        raise ValueError(
            "SHAP input contains NaN or infinite values."
        )

    return array


# =========================================================
# 7. SHAP OUTPUT NORMALIZATION
# =========================================================

def normalize_shap_values(
    shap_output,
    class_index,
    number_of_classes,
    number_of_features
):

    # SHAP Explanation object
    if hasattr(shap_output, "values"):
        shap_output = shap_output.values

    # Older SHAP versions return list per class
    if isinstance(shap_output, list):

        if len(shap_output) == 0:
            raise ValueError("SHAP returned an empty result.")

        selected_index = min(
            class_index,
            len(shap_output) - 1
        )

        values = np.asarray(
            shap_output[selected_index],
            dtype=float
        )

    else:

        values = np.asarray(
            shap_output,
            dtype=float
        )

        # Binary/multiclass SHAP output
        if values.ndim == 3:

            # (samples, features, classes)
            if (
                values.shape[1] == number_of_features
                and values.shape[2] == number_of_classes
            ):

                values = values[
                    0, :, class_index
                ]

            # (classes, samples, features)
            elif (
                values.shape[0] == number_of_classes
                and values.shape[2] == number_of_features
            ):

                values = values[
                    class_index, 0, :
                ]

            # (samples, classes, features)
            elif (
                values.shape[0] == 1
                and values.shape[1] == number_of_classes
                and values.shape[2] == number_of_features
            ):

                values = values[
                    0, class_index, :
                ]

            else:

                raise ValueError(
                    f"Unsupported SHAP output shape: {values.shape}"
                )

        elif values.ndim == 2:

            if values.shape[0] == 1:
                values = values[0]

            elif values.shape[1] == number_of_features:
                values = values[0]

            else:
                raise ValueError(
                    f"Unsupported SHAP output shape: {values.shape}"
                )

        elif values.ndim != 1:

            raise ValueError(
                f"Unsupported SHAP dimensions: {values.ndim}"
            )

    values = np.asarray(
        values,
        dtype=float
    ).reshape(-1)

    if len(values) != number_of_features:

        raise ValueError(
            f"SHAP returned {len(values)} values, "
            f"but model has {number_of_features} features."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "SHAP values contain NaN or infinite values."
        )

    return values


# =========================================================
# 8. SHAP EXPLANATION
# =========================================================

def show_shap_explanation(result):

    disease_key = st.session_state.selected_disease

    if not disease_key:

        st.warning(
            "Please select a disease model first."
        )
        return

    assets = model_assets.get(disease_key)

    if assets is None:

        st.error(
            f"Model assets not found: {disease_key}"
        )
        return

    model = assets["model"]

    columns = list(
        assets["columns"]
    )

    # Prepare numerical input
    try:

        input_array = get_processed_array(
            result,
            columns
        )

    except Exception as e:

        st.error(
            f"SHAP input preparation failed: "
            f"{type(e).__name__}: {e}"
        )
        return

    # Import SHAP
    try:

        import shap

    except ImportError:

        st.error(
            "SHAP is not installed. "
            "Run: pip install shap"
        )
        return

    model_name = type(model).__name__

    model_classes = list(
        getattr(model, "classes_", [])
    )

    if not model_classes:

        st.warning(
            "Model class information is unavailable."
        )
        return

    predicted_class = result.get("prediction")

    if predicted_class is None:

        st.warning(
            "Prediction class is unavailable."
        )
        return

    # Find predicted class index
    class_index = 0

    for i, class_value in enumerate(model_classes):

        if str(class_value) == str(predicted_class):

            class_index = i
            break

    st.subheader(
        "SHAP Feature Importance"
    )

    st.caption(
        f"Model: {model_name} | "
        f"Explained class: {predicted_class}"
    )

    try:

        # ---------------------------------------------
        # TREE-BASED MODELS
        # ---------------------------------------------

        tree_models = [
            "ExtraTreesClassifier",
            "RandomForestClassifier",
            "GradientBoostingClassifier",
            "XGBClassifier",
            "CatBoostClassifier"
        ]

        if model_name in tree_models:

            explainer = shap.TreeExplainer(model)

            shap_output = explainer.shap_values(
                input_array
            )

        # ---------------------------------------------
        # KERNEL SHAP MODELS
        # ---------------------------------------------

        elif model_name in [
            "SVC",
            "GaussianNB"
        ]:

            if not hasattr(model, "predict_proba"):

                st.warning(
                    "This model does not support predict_proba."
                )
                return

            # Baseline in scaled feature space
            background = np.zeros(
                (1, len(columns)),
                dtype=float
            )

            explainer = shap.KernelExplainer(
                model.predict_proba,
                background
            )

            shap_output = explainer.shap_values(
                input_array,
                nsamples=100
            )

        else:

            st.warning(
                f"SHAP is not configured for {model_name}."
            )
            return

        # Normalize output
        values = normalize_shap_values(
            shap_output=shap_output,
            class_index=class_index,
            number_of_classes=len(model_classes),
            number_of_features=len(columns)
        )

        # ---------------------------------------------
        # CREATE EXPLANATION TABLE
        # ---------------------------------------------

        explanation_df = pd.DataFrame({

            "Feature": columns,

            "SHAP Value": values,

            "Absolute Impact": np.abs(values)

        })

        explanation_df = explanation_df.sort_values(
            "Absolute Impact",
            ascending=False
        )

        top_features = explanation_df.head(15)

        st.markdown(
            "**Top 15 features influencing the explained model output**"
        )

        st.bar_chart(
            top_features.set_index("Feature")["SHAP Value"]
        )

        st.dataframe(
            top_features,
            use_container_width=True,
            hide_index=True
        )

        st.success(
            "SHAP explanation generated successfully."
        )

        st.caption(
            "Positive SHAP values increase the explained class output; "
            "negative SHAP values decrease it. SHAP explains model "
            "behavior, not medical causation."
        )

    except Exception as e:

        st.error(
            f"SHAP explanation failed: {type(e).__name__}: {e}"
        )

        st.info(
            "The prediction result is retained. "
            "This error affects the explanation stage only."
        )


# =========================================================
# 9. HEADER
# =========================================================

st.title(
    "🩺 AI Multi-Disease Prediction System"
)

st.markdown(
    """
    **LLM-Guided Disease Shortlisting | Disease-Specific
    Machine Learning | Explainable AI**

    A research prototype integrating local LLM-based symptom
    understanding with seven disease-specific ML models.
    """
)

st.warning(
    "Educational and research use only. This system is not a "
    "medical diagnostic tool. Its outputs must not be used "
    "to make treatment decisions."
)


# =========================================================
# 10. SIDEBAR
# =========================================================

with st.sidebar:

    st.header("System Status")

    st.success(
        f"Successfully loaded: {len(model_assets)} / 7 models"
    )

    if model_errors:

        st.error(
            f"Failed models: {len(model_errors)}"
        )

        for name, error in model_errors.items():

            st.write(
                f"{name}: {error}"
            )

    st.divider()

    st.subheader(
        "Available Disease Models"
    )

    for key, name in DISEASE_NAMES.items():

        if key in model_assets:

            st.write(f"✅ {name}")

        else:

            st.write(f"❌ {name}")

    st.divider()

    st.write("Local LLM: llama3.2:3b")
    st.write("LLM Provider: Ollama")


# =========================================================
# 11. STEP 1 - SYMPTOM UNDERSTANDING
# =========================================================

st.header(
    "Step 1: Symptom Understanding"
)

symptom_text = st.text_area(
    "Describe your symptoms",

    value=st.session_state.symptom_text,

    placeholder=(
        "Example: I have frequent urination, increased thirst "
        "and unexplained fatigue."
    ),

    height=120
)

if st.button(
    "Analyze Symptoms",
    type="primary"
):

    if not symptom_text.strip():

        st.warning(
            "Please enter your symptoms."
        )

    else:

        try:

            from llm_agent import analyze_symptoms

            with st.spinner(
                "Analyzing symptoms using local Ollama LLM..."
            ):

                analysis = analyze_symptoms(
                    symptom_text
                )

            st.session_state.symptom_text = symptom_text

            st.session_state.symptom_analysis = analysis

            st.session_state.selected_disease = None

            st.session_state.prediction_result = None

            st.session_state.llm_explanation = None

            st.rerun()

        except Exception as e:

            st.error(
                f"Symptom analysis failed: "
                f"{type(e).__name__}: {e}"
            )


# =========================================================
# 12. DISPLAY SYMPTOM ANALYSIS
# =========================================================

analysis = st.session_state.symptom_analysis

if analysis is not None:

    data = get_analysis_data(
        analysis
    )

    st.subheader(
        "Symptom Analysis Result"
    )

    explanation = data.get(
        "analysis",
        ""
    )

    if explanation:

        st.write(explanation)

    candidates = normalize_candidates(
        analysis
    )

    if candidates:

        st.markdown(
            "**Suggested disease categories (maximum two):**"
        )

        for candidate in candidates:

            st.info(
                DISEASE_NAMES[candidate]
            )

    else:

        st.info(
            "The LLM did not return a valid disease category. "
            "You can manually select a model below."
        )

    recommendation = data.get(
        "recommended_clinical_evaluation"
    )

    if recommendation:

        st.markdown(
            "**Additional guidance:**"
        )

        st.write(recommendation)


# =========================================================
# 13. STEP 2 - DISEASE SELECTION
# =========================================================

st.header(
    "Step 2: Select Disease Model"
)

candidate_keys = (
    normalize_candidates(analysis)
    if analysis is not None
    else []
)

available_keys = [
    key for key in DISEASE_NAMES
    if key in model_assets
]

selection_options = list(
    dict.fromkeys(
        candidate_keys + available_keys
    )
)

if selection_options:

    selected_disease = st.selectbox(
        "Choose a disease model",

        options=selection_options,

        index=None,

        placeholder="Select a disease...",

        format_func=lambda key: DISEASE_NAMES[key]
    )

    if (
        selected_disease
        != st.session_state.selected_disease
    ):

        st.session_state.selected_disease = selected_disease

        st.session_state.prediction_result = None

        st.session_state.llm_explanation = None

else:

    selected_disease = None

    st.error(
        "No disease models are available."
    )


# =========================================================
# 14. STEP 3 - FEATURE INPUT
# =========================================================

if selected_disease:

    disease_name = DISEASE_NAMES[selected_disease]

    st.divider()

    st.header(
        "Step 3: Clinical Feature Input"
    )

    st.write(
        f"Selected model: **{disease_name}**"
    )

    feature_names = engine.get_features(
        selected_disease
    )

    st.info(
        f"This model requires {len(feature_names)} features. "
        "Input values must follow the exact training feature "
        "definitions, units and categorical encoding."
    )

    st.warning(
        "These are raw numeric model inputs, not a clinically "
        "validated questionnaire. Do not enter arbitrary zero "
        "values or guessed measurements."
    )

    with st.form(
        "clinical_feature_form"
    ):

        user_input = {}

        left, right = st.columns(2)

        for index, feature in enumerate(feature_names):

            column = (
                left if index % 2 == 0 else right
            )

            with column:

                user_input[feature] = st.number_input(
                    label=feature,

                    value=0.0,

                    format="%.6f",

                    key=f"{selected_disease}_{feature}"
                )

        submitted = st.form_submit_button(
            "Run Disease Prediction",
            type="primary"
        )

    if submitted:

        try:

            with st.spinner(
                "Running disease-specific ML prediction..."
            ):

                result = engine.predict(
                    selected_disease,
                    user_input
                )

            if not isinstance(result, dict):

                raise ValueError(
                    "Prediction engine returned an invalid result."
                )

            if result.get("error"):

                raise ValueError(
                    result["error"]
                )

            # Keep feature names for XAI
            result["feature_names"] = feature_names

            st.session_state.prediction_result = result

            st.session_state.llm_explanation = None

            st.rerun()

        except Exception as e:

            st.error(
                f"Prediction failed: "
                f"{type(e).__name__}: {e}"
            )


# =========================================================
# 15. STEP 4 - PREDICTION RESULT
# =========================================================

result = st.session_state.prediction_result

if result is not None:

    st.divider()

    st.header(
        "Step 4: Prediction Result"
    )

    prediction_label = get_prediction_label(
        result
    )

    confidence = result.get(
        "confidence"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Class",
            prediction_label
        )

    with col2:

        if confidence is not None:

            st.metric(
                "Model Confidence",
                f"{float(confidence) * 100:.2f}%"
            )

        else:

            st.metric(
                "Model Confidence",
                "Not available"
            )

    st.caption(
        "Model confidence is not necessarily a clinically "
        "validated probability of disease."
    )

    probabilities = get_probability_dict(
        result
    )

    if probabilities:

        st.subheader(
            "Class Probabilities"
        )

        probability_df = pd.DataFrame({

            "Class": list(probabilities.keys()),

            "Probability": [
                float(value)
                for value in probabilities.values()
            ]

        })

        st.bar_chart(
            probability_df.set_index("Class")
        )


# =========================================================
# 16. STEP 5 - EXPLAINABLE AI
# =========================================================

if result is not None:

    st.divider()

    st.header(
        "Step 5: Explainable AI"
    )

    show_shap_explanation(
        result
    )


# =========================================================
# 17. STEP 6 - LLM EXPLANATION
# =========================================================

if result is not None:

    st.divider()

    st.header(
        "Step 6: Natural Language Explanation"
    )

    if st.button(
        "Explain Prediction with LLM"
    ):

        try:

            from llm_agent import explain_prediction

            with st.spinner(
                "Generating natural language explanation..."
            ):

                response = explain_prediction(

                    disease=DISEASE_NAMES.get(
                        st.session_state.selected_disease
                    ),

                    prediction=prediction_label,

                    confidence=confidence,

                    features=result.get(
                        "input_features"
                    ),

                    result=result
                )

            if isinstance(response, dict):

                explanation = response.get(
                    "explanation",
                    str(response)
                )

            else:

                explanation = str(response)

            st.session_state.llm_explanation = explanation

        except Exception as e:

            st.error(
                f"LLM explanation failed: "
                f"{type(e).__name__}: {e}"
            )

    if st.session_state.llm_explanation:

        st.subheader(
            "Prediction Explanation"
        )

        st.write(
            st.session_state.llm_explanation
        )

    st.caption(
        "The LLM explains the existing ML output. It does not "
        "change the model's predicted class or probability."
    )


# =========================================================
# 18. RESET
# =========================================================

st.divider()

if st.button(
    "Start New Evaluation"
):

    for key, value in DEFAULT_STATE.items():

        st.session_state[key] = value

    st.rerun()


# =========================================================
# 19. FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Multi-Disease Prediction System | "
    "Research Prototype | "
    "Seven Disease-Specific Machine Learning Models"
)
