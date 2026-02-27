from pydantic import BaseModel
from typing import Dict, Any


# ─── Request Schemas ────────────────────────────────────────

class PredictionRequest(BaseModel):
    """Generic prediction request — flat key-value feature dict."""

    class Config:
        json_schema_extra = {
            "example": {
                "age": 25,
                "spend": 1200.50,
                "clicks": 45,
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
