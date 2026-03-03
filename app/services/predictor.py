import numpy as np
from app.models.registry import registry


def predict(model_name: str, features: dict) -> dict:
    """
    Generic prediction function — works for both classification and regression models.

    Args:
        model_name: Name of the model (must be loaded in registry)
        features:   Dict of feature_name -> value

    Returns:
        For Classification: Dict with probabilities, predicted_class, and confidence
        For Regression: Dict with prediction value
    """
    import logging
    logger = logging.getLogger(__name__)

    model = registry.get_model(model_name)
    model_features = registry.get_features(model_name)

    # logger.info(f"Model: {model_name}, Num features expected: {len(model_features)}")
    # logger.info(f"Received {len(features)} features for prediction")

    # Build numpy array in the exact feature order the model expects
    values = []
    for col in model_features:
        val = features.get(col, 0)
        try:
            values.append(float(val))
        except (ValueError, TypeError):
            logger.warning(f"Could not convert {col}={val} to float, using 0.0")
            values.append(0.0)

    X = np.array([values], dtype=np.float32)
    # logger.info(f"Input array shape: {X.shape}")

    # Check if model is classification or regression
    if hasattr(model, 'predict_proba'):
        # Classification model
        proba = model.predict_proba(X)[0]
        return {
            "type": "classification",
            "probabilities": {
                str(i): round(float(p), 4) for i, p in enumerate(proba)
            },
            "predicted_class": int(np.argmax(proba)),
            "confidence": round(float(np.max(proba)), 4),
        }
    else:
        # Regression model
        prediction = model.predict(X)[0]
        return {
            "type": "regression",
            "prediction": round(float(prediction), 4),
        }