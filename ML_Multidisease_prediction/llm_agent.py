
import os
import json
import re
import requests

# ==========================================
# OLLAMA CONFIGURATION
# ==========================================

MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

OLLAMA_TIMEOUT = int(
    os.getenv("OLLAMA_TIMEOUT", "240")
)

AVAILABLE_DISEASES = [
    "breast_cancer",
    "diabetes",
    "heart_disease",
    "hepatitis",
    "kidney_disease",
    "lung_cancer",
    "stroke"
]


# ==========================================
# OLLAMA CHAT
# ==========================================

def ollama_chat(messages, temperature=0.1, timeout=None):

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=timeout or OLLAMA_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        content = result.get("message", {}).get("content", "")

        if not content:
            raise RuntimeError("Ollama returned an empty response.")

        return content

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is running."
        )

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Ollama request timed out. Please try again."
        )

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama API error: {e}")


# ==========================================
# JSON PARSER
# ==========================================

def extract_json(text):

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.IGNORECASE
    )

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError("LLM did not return valid JSON.")


# ==========================================
# SYMPTOM ANALYSIS
# ==========================================

def analyze_symptoms(symptom_text):

    if not isinstance(symptom_text, str) or not symptom_text.strip():
        raise ValueError("Symptom description cannot be empty.")

    system_prompt = """
You are a symptom-understanding assistant for an educational
multi-disease research prototype.

Your task is to understand the user's symptom description and
suggest at most TWO relevant disease categories from this exact list:

1. breast_cancer
2. diabetes
3. heart_disease
4. hepatitis
5. kidney_disease
6. lung_cancer
7. stroke

Rules:
- Do not diagnose the user.
- Do not claim that a disease is confirmed.
- Suggest zero, one, or at most two categories.
- Do not invent symptoms the user did not mention.
- Consider negation. For example, "I do not have chest pain"
  does not mean the user has chest pain.
- If the symptoms are too vague, return an empty list.
- Mention when symptoms may require urgent medical evaluation.
- The disease categories are only for routing to a model.
- Return ONLY valid JSON. No Markdown.

Required JSON structure:
{
  "disease_categories": ["heart_disease"],
  "analysis": "Brief explanation of the symptom description.",
  "recommended_clinical_evaluation": "Appropriate next-step guidance."
}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": symptom_text.strip()
        }
    ]

    response = ollama_chat(
        messages,
        temperature=0.1
    )

    data = extract_json(response)

    candidates = data.get("disease_categories", [])

    if not isinstance(candidates, list):
        candidates = []

    valid_candidates = []

    for item in candidates:

        if not isinstance(item, str):
            continue

        key = item.strip().lower()

        if key in AVAILABLE_DISEASES and key not in valid_candidates:
            valid_candidates.append(key)

    data["disease_categories"] = valid_candidates[:2]

    data.setdefault("analysis", "")
    data.setdefault("recommended_clinical_evaluation", "")

    return {
        "success": True,
        "analysis": data.get("analysis", ""),
        "data": data
    }


# ==========================================
# PREDICTION EXPLANATION
# ==========================================

def explain_prediction(
    disease=None,
    prediction=None,
    probability=None,
    important_features=None,
    confidence=None,
    features=None,
    result=None,
    **kwargs
):

    if probability is None:
        probability = confidence

    if important_features is None:
        important_features = features

    if result is not None and not isinstance(result, dict):
        result = str(result)

    system_prompt = """
You are an AI explanation assistant for an educational
machine-learning research prototype.

Explain the supplied model output in simple language.

Rules:
- Do not change or reinterpret the predicted class.
- Do not calculate a new probability.
- Do not claim the result is a medical diagnosis.
- Explain that model confidence is not necessarily a
  clinically validated disease probability.
- Do not invent clinical facts or feature contributions.
- If feature importance is unavailable, say so.
- Recommend consulting a qualified healthcare professional
  for real medical concerns.
"""

    user_data = {
        "disease": disease,
        "model_prediction": prediction,
        "model_probability_or_confidence": probability,
        "important_features": important_features,
        "prediction_result": result
    }

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": json.dumps(
                user_data,
                ensure_ascii=False,
                default=str
            )
        }
    ]

    explanation = ollama_chat(
        messages,
        temperature=0.2
    )

    return {
        "success": True,
        "explanation": explanation
    }
