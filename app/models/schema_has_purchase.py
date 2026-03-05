from pydantic import BaseModel
from typing import Dict, Any


# ─── Request Schemas ────────────────────────────────────────

class Has_Purchase_Request(BaseModel):
    device_tier: Any
    device_name: Any
    device_recency: Any
    channel: Any
    location_city: Any
    landing_page_handle: Any
    person_score: Any
    os_name: Any
    os_version: Any
    network_provider: Any

# ─── Response Schemas ───────────────────────────────────────
class Has_Purchase_Response(BaseModel):
    has_purchase: str
    label: int
    predict_has_purchase_probability: float 
    
