from fastapi import APIRouter, HTTPException
from app.models.schemas import LtvResponse
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/ltv", response_model=LtvResponse)
def predict_ltv(body: dict):
    """
    Predict customer Lifetime Value (LTV) from input features.

    Accepts a flat JSON object with feature key-value pairs.
    Returns predicted LTV value and confidence score.
    """
    try:
        result = predict("ltv", body)

        return LtvResponse(
            predicted_ltv=float(result["predicted_class"]),
            confidence=result["confidence"],
            probabilities=result["probabilities"],
        )
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
