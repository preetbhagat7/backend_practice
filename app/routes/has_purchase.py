from fastapi import APIRouter, HTTPException, Body
from app.models.schemas import has_purchaseResponse
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])

LABEL_MAP = {0: "NO", 1: "Yes"}


@router.post("/has_purchase", response_model=has_purchaseResponse)
def predict_has_purchase(body: dict = Body(...)):
    """
    Predict Has_purchase from input features.
    Accepts a flat JSON object with feature key-value pairs.
    Returns has_purchase label and probability.
    """
    try:
        result = predict("has_purchase", body)
        predicted = result["predicted_class"]

        return has_purchaseResponse(
            has_purchase=LABEL_MAP[predicted],
            probability=result["probabilities"].get(str(predicted), 0.0)
        )

    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
