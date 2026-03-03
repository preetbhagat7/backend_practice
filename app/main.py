import logging
from contextlib import asynccontextmanager

from  fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import MODEL_CONFIG, MODEL_DIR
from app.models.registry import registry
from app.routes import health, gender, ltv, has_purchase, ad_roas
from app.routes.ad_roas.service import ad_roas_service

# ─── Logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models into memory at startup."""
    logger.info(f"📦 Loading {len(MODEL_CONFIG)} model(s) from {MODEL_DIR} ...")

    # Load standard pkl models
    for name, filename in MODEL_CONFIG.items():
        file_path = MODEL_DIR / filename
        registry.load_model(name, str(file_path))

    # Load specialized torch model
    ad_roas_service.load_model()

    logger.info(
        f"🚀 All models loaded: {registry.loaded_models}. Server ready."
    )
    yield
    logger.info("👋 Shutting down.")


app = FastAPI(
    title="ML Prediction API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Register Routes ────────────────────────────────────────
app.include_router(health.router)
app.include_router(gender.router)
app.include_router(ltv.router)
app.include_router(has_purchase.router)
app.include_router(ad_roas.router)
