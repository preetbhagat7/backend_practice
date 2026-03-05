from pydantic import BaseModel
from typing import Dict, Any


# ─── Request Schemas ────────────────────────────────────────

class Gender_Request(BaseModel):
    brand: str
    device_tier: float
    device_name: str
    device_recency: float
    device_manufacturer: str
    visit_count: int
    session_duration_sec: int
    channel: str
    location_city: str
    location_region: str
    location_country: str
    location_city_tier: str
    landing_page_handle: str
    is_bounced: int
    is_engaged: int
    person_score: int
    intent_score: int
    os_name: str
    os_version: str
    network_provider: str
    internet_speed: str
    battery_level: int
    is_battery_charging: bool
    primary_language: str
    associated_region: str
    is_engaged_session: int
    is_bounced_session: int
    hour_key: int
    is_returned: bool
    session_intensity: int


# ─── Response Schemas ───────────────────────────────────────

class Gender_Response(BaseModel):
    gender: str
    label: int
    female_probability: float