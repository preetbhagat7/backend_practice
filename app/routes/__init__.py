from fastapi import APIRouter
from app.routes import health, gender, ltv, has_purchase
router = APIRouter()

router.include_router(health.router, tags=["Health"])
router.include_router(gender.router, tags=["Gender"])
router.include_router(ltv.router, tags=["LTV"])
router.include_router(has_purchase.router, tags=["Has Purchase"])