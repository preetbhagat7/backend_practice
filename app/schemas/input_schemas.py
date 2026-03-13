from pydantic import BaseModel


class PredictionRequest(BaseModel):

    device_tier: int
    device_name: str
    device_recency: int
    channel: str
    location_city: str
    landing_page_handle: str
    person_score: float
    os_name: str
    os_version: str
    network_provider: str
    avg_intent: float
    avg_person_score: float
    sum_purchases: int
    sum_order_items: int
    sum_is_engaged: int
    avg_session_duration_sec: float
    brand: str
    device_manufacturer: str
    visit_count: int
    session_duration_sec: float
    location_region: str
    location_country: str
    location_city_tier: str
    is_bounced: int
    is_engaged: int
    intent_score: float
    internet_speed: str
    battery_level: float
    is_battery_charging: bool
    primary_language: str
    associated_region: str
    is_engaged_session: int
    is_bounced_session: int
    hour_key: int
    is_returned: bool
    session_intensity: float