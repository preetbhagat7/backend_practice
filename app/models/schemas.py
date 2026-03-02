from pydantic import BaseModel
from typing import Dict, Any


# ─── Request Schemas ────────────────────────────────────────

class PredictionRequest(BaseModel):
    """Generic prediction request — flat key-value feature dict."""
    device_tier: int
    device_recency: int
    avg_intent: float
    avg_person_score: float
    sum_purchases: int
    sum_order_items: int
    sum_is_engaged: int
    avg_session_duration_sec: int

    class Config:
        json_schema_extra = {
            "example": {
                "device_tier": 3,
                "device_recency": 3,
                "avg_intent": 0.80,
                "avg_person_score": 0.80,
                "sum_purchases": 0,
                "sum_order_items": 0,
                "sum_is_engaged": 0,
                "avg_session_duration_sec": 1000
            }
        }


# ─── Response Schemas ───────────────────────────────────────

class GenderResponse(BaseModel):
    gender: str
    label: int
    female_probability: float


class LtvResponse(BaseModel):
    predicted_ltv: float
    confidence: float
    probabilities: Dict[str, float]


class Has_Purchase_Response(BaseModel):
    has_purchase: str
    label: int
    predict_has_purchase_probability: float