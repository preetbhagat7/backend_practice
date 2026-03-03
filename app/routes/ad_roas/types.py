from pydantic import BaseModel
from typing import List


class AdForecastRequest(BaseModel):
    audience: str
    funnel: str
    destination: str
    form_factor: str
    budget: float
    initial_roas_timeline: List[float]
    initial_spend_timeline: List[float]


class AdForecastResponse(BaseModel):
    forecasted_roas: List[float]
