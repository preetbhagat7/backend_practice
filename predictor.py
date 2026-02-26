import pickle
import numpy as np
import json
import sys

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "xgb_gender_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

MODEL_FEATURES = list(model.feature_names_in_)


# ---------------- CORE FUNCTION ----------------
def predict_gender(features: dict) -> dict:
    """Ultra-lean prediction using numpy only — no pandas overhead."""

    # Build a 1D numpy array in the exact feature order
    values = []
    for col in MODEL_FEATURES:
        val = features.get(col, 0)
        try:
            values.append(float(val))
        except (ValueError, TypeError):
            values.append(0.0)

    X = np.array([values], dtype=np.float32)

    # Single call — predict_proba gives us both label and probability
    proba = model.predict_proba(X)[0]
    female_prob = float(proba[1])
    label = 1 if female_prob >= 0.5 else 0

    return {
        "gender": "Female" if label == 1 else "Male",
        "label": label,
        "female_probability": round(female_prob, 4)
    }


# ---------------- ENTRY POINT FOR JS ----------------
if __name__ == "__main__":
    try:
        input_json = sys.argv[1]
        features = json.loads(input_json)

        result = predict_gender(features)

        # IMPORTANT: ONLY JSON OUTPUT
        print(json.dumps(result))

    except Exception as e:
        print(json.dumps({"error": str(e)}))