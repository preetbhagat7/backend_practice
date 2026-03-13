from fastapi import APIRouter
from app.models.registry import registry

router = APIRouter(tags=["health"])


@router.get("/")
def root():
    """Basic liveness check."""
    return {"message": "ML Prediction API is running"}


@router.get("/health")
def health():
    """Detailed health check — reports which models are loaded."""
    return {
        "status": "healthy" if registry.loaded_models else "unhealthy",
        "models_loaded": registry.loaded_models,
        "total_models": len(registry.loaded_models),
    }