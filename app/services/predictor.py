import numpy as np
from app.models.registry import registry


def predict(model_name: str, features: dict) -> dict:
    """
    Generic prediction function — works for any registered model.

    Args:
        model_name: Name of the model (must be loaded in registry)
        features:   Dict of feature_name -> value

    Returns:
        Dict with probabilities, predicted_class, and confidence
    """
    model = registry.get_model(model_name)
    model_features = registry.get_features(model_name)

    # Build numpy array in the exact feature order the model expects
    values = []
    for col in model_features:
        val = features.get(col, 0)
        try:
            values.append(float(val))
        except (ValueError, TypeError):
            values.append(0.0)

    X = np.array([values], dtype=np.float32)

    # predict_proba gives us probabilities for each class
    proba = model.predict_proba(X)[0]

    return {
        "probabilities": {
            str(i): round(float(p), 4) for i, p in enumerate(proba)
        },
        "predicted_class": int(np.argmax(proba)),
        "confidence": round(float(np.max(proba)), 4),
    }
