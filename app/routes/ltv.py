from fastapi import APIRouter, HTTPException
from app.models.schema_ltv import Ltv_Response, Ltv_Request
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/ltv", response_model=Ltv_Response)
def predict_ltv(request: Ltv_Request):
    """
    Predict customer Lifetime Value (LTV) from input features.

    Accepts a flat JSON object with feature key-value pairs.
    Returns predicted LTV value.
    """
    try:
        result = predict("ltv", request.dict())

        if result["type"] == "regression":
            return Ltv_Response(
                ltv=float(result["prediction"]),
                label=0,  # Placeholder — adjust as needed
                predict_ltv_probability=1.0,
            )
        else:
            # Fallback for classification if needed
            return Ltv_Response(
                ltv=float(result["predicted_class"]),
                label=0,  # Placeholder — adjust as needed
                predict_ltv_probability=1.0,
            )
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
