from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "model_store"



MODEL_CONFIG = {
    "gender": "xgb_gender_model.pkl",
    "ltv": "ltv_xgb_model.pkl",
    "has_purchase": "has_purchase.pkl",
}
