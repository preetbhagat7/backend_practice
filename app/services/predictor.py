import numpy as np
from app.models.registry import registry


def predict(model_name: str, features: dict) -> dict:
    """
    Generic prediction function — works for ANY registered model.
    Automatically detects classifier vs regressor.

    Args:
        model_name: Name of the model (must be loaded in registry)
        features:   Dict of feature_name -> value

    Returns:
        Dict with prediction results (format depends on model type)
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

    # Auto-detect: Classifier (has predict_proba) vs Regressor
    if hasattr(model, 'predict_proba'):
        # Classification model
        proba = model.predict_proba(X)[0]
        return {
            "probabilities": {
                str(i): round(float(p), 4) for i, p in enumerate(proba)
            },
            "predicted_class": int(np.argmax(proba)),
            "confidence": round(float(np.max(proba)), 4),
        }
    else:
        # Regression model
        pred = model.predict(X)[0]
        return {
            "predicted_value": round(float(pred), 4),
            "confidence": 1.0,
            "probabilities": {},
        }
