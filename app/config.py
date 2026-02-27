from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "ml_models"



MODEL_CONFIG = {
    "gender": "xgb_gender_model.pkl",

}
