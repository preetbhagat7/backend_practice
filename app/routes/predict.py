from fastapi import APIRouter
from app.services.predictor import predict
from app.models.registry import registry
from app.schemas.input_schemas import PredictionRequest

router = APIRouter()

@router.post("/predict")
def predict_all(payload: PredictionRequest):

    results = {}

    for model_name in registry.loaded_models:
        results[model_name] = predict(model_name, payload.dict())

    return {
        "models_run": registry.loaded_models,
        "results": results
    }