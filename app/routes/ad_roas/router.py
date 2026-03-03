from fastapi import APIRouter, HTTPException
from .types import AdForecastRequest, AdForecastResponse
from .service import ad_roas_service

router = APIRouter(prefix="/predict", tags=["ad-forecast"])


@router.post("/ad/roas", response_model=AdForecastResponse)
async def predict_ad_roas(request: AdForecastRequest):
    try:
        result = ad_roas_service.predict(request)
        return AdForecastResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
