import pandas as pd
from app.models.registry import registry


def predict(model_name: str, features: dict) -> dict:
    """
    Generic prediction function — works for both classification and regression models.
    """

    import logging
    logger = logging.getLogger(__name__)

    model = registry.get_model(model_name)
    model_features = registry.get_features(model_name)

    # Build feature list in correct order
    values = []
    for col in model_features:
        val = features.get(col, 0)

        try:
            values.append(float(val))
        except (ValueError, TypeError):
            logger.warning(f"Could not convert {col}={val} to float, using 0.0")
            values.append(0.0)

    # ✅ Use DataFrame instead of NumPy
    X = pd.DataFrame([values], columns=model_features)

    LABEL_MAPS = {
        "gender": {
            1: "Male",
            0: "Female"
        },
        "has_purchase": {
            0: "No Purchase",
            1: "Purchase"
        }
    }

    # Classification model
    if hasattr(model, "predict_proba"):

        proba = model.predict_proba(X)[0]

        predicted_class = int(proba.argmax())
        confidence = round(float(proba.max()), 4)

        label = LABEL_MAPS.get(model_name, {}).get(predicted_class, predicted_class)

        return {
            "type": "classification",
            "probabilities": {
                str(i): round(float(p), 4) for i, p in enumerate(proba)
            },
            "predicted_class": predicted_class,
            "label": label,
            "confidence": confidence
        }

    # Regression model
    else:

        prediction = model.predict(X)[0]

        return {
            "type": "regression",
            "prediction": round(float(prediction), 4)
        }