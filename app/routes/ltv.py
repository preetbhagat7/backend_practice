from fastapi import APIRouter, HTTPException
from app.models.schemas import LtvResponse, PredictionRequest
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/ltv", response_model=LtvResponse)
def predict_ltv(request: PredictionRequest):
    """
    Predict customer Lifetime Value (LTV) from input features.

    Accepts a flat JSON object with feature key-value pairs.
    Returns predicted LTV value.
    """
    try:
        result = predict("ltv", request.dict())

        if result["type"] == "regression":
            return LtvResponse(
                predicted_ltv=float(result["prediction"]),
                confidence=1.0,
                probabilities={"ltv": float(result["prediction"])},
            )
        else:
            # Fallback for classification if needed
            return LtvResponse(
                predicted_ltv=float(result["predicted_class"]),
                confidence=result["confidence"],
                probabilities=result["probabilities"],
            )
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
