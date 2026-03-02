from fastapi import APIRouter, HTTPException, Body
from app.models.schemas import GenderResponse
from app.services.predictor import predict

router = APIRouter(prefix="/predict", tags=["predictions"])

LABEL_MAP = {0: "Male", 1: "Female"}


@router.post("/gender", response_model=GenderResponse)
def predict_gender(body: dict = Body(...)):
    """
    Predict gender from input features.

    Accepts a flat JSON object with feature key-value pairs.
    Returns gender label, numeric label, and female probability.
    """
    try:
        result = predict("gender", body)
        predicted = result["predicted_class"]

        return GenderResponse(
            gender=LABEL_MAP[predicted],
            label=predicted,
            female_probability=result["probabilities"].get("1", 0.0),
        )
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
