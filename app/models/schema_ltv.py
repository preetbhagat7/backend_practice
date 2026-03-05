from pydantic import BaseModel
from typing import Dict, Any


# ─── Request Schemas ────────────────────────────────────────

class Ltv_Request(BaseModel):
    
    device_tier: int
    device_recency: int
    avg_intent: float
    avg_person_score: float
    sum_purchases: int
    sum_order_items: int
    sum_is_engaged: int
    avg_session_duration_sec: int

# ─── Response Schemas ───────────────────────────────────────
class Ltv_Response(BaseModel):
    ltv: float
    label: int
    predict_ltv_probability: float 
    
