from fastapi import APIRouter
from app.routes import health, predict

router = APIRouter()

router.include_router(health.router, tags=["Health"])
router.include_router(predict.router, tags=["Prediction"])