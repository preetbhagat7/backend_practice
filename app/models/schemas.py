from pydantic import BaseModel
from typing import Dict, Any, Optional


class PredictionRequest(BaseModel):
    features: Dict[str, Any]


class PredictionResponse(BaseModel):
    model_name: str
    prediction: Any
    probabilities: Optional[Dict[str, float]] = None