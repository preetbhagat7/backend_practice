from fastapi import APIRouter, HTTPException, Body
from app.models.schema_has_purchase import Has_Purchase_Response, Has_Purchase_Request
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])

LABEL_MAP = {0: "False", 1: "True"}


@router.post("/has_purchase", response_model=Has_Purchase_Response)
def predict_has_purchase(request: Has_Purchase_Request):
    """
    Predict has_purchase from input features.

    Accepts a flat JSON object with feature key-value pairs.
    Returns has_purchase label, numeric label, and probability of True.
    """
    try:
        result = predict("has_purchase", request.dict())
        predicted = result["predicted_class"]

        return Has_Purchase_Response(
            has_purchase=LABEL_MAP[predicted],
            label=predicted,
            predict_has_purchase_probability=result["probabilities"].get("1", 0.0),
        )
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
