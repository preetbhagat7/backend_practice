import os
import pickle
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

MODEL_FOLDER = "model_store"


class ModelRegistry:
    """
    Centralized in-memory registry for all ML models.
    """

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        def is_ready(self):
            return bool(self.loaded_models)

    # ─────────────────────────────────────────────
    # Auto Load All Models From Folder
    # ─────────────────────────────────────────────
    def load_all_models(self) -> None:
        """Load all .pkl models from MODEL_FOLDER."""
        if not os.path.exists(MODEL_FOLDER):
            logger.warning(f"⚠ Model folder '{MODEL_FOLDER}' not found.")
            return

        for file in os.listdir(MODEL_FOLDER):
            if file.endswith(".pkl"):
                model_name = file.replace(".pkl", "")
                file_path = os.path.join(MODEL_FOLDER, file)
                self.load_model(model_name, file_path)

    # ─────────────────────────────────────────────
    # Load Single Model
    # ─────────────────────────────────────────────
    def load_model(self, name: str, file_path: str) -> None:
        try:
            with open(file_path, "rb") as f:
                model = pickle.load(f)

            self._models[name] = model

            features = list(getattr(model, "feature_names_in_", []))

            model_type = self._detect_model_type(model)

            self._metadata[name] = {
                "features": features,
                "type": model_type
            }

            size_kb = round(os.path.getsize(file_path) / 1024, 1)

            logger.info(
                f"✅ Loaded '{name}' ({model_type}, "
                f"{len(features)} features, {size_kb} KB)"
            )

        except Exception as e:
            logger.error(f"❌ Failed loading '{name}': {e}")
            raise

    # ─────────────────────────────────────────────
    # Detect Model Type
    # ─────────────────────────────────────────────
    def _detect_model_type(self, model: Any) -> str:
        if hasattr(model, "predict_proba"):
            return "classifier"
        return "regressor"

    # ─────────────────────────────────────────────
    # Getters
    # ─────────────────────────────────────────────
    def get_model(self, name: str) -> Any:
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found")
        return self._models[name]

    def get_features(self, name: str) -> List[str]:
        return self._metadata.get(name, {}).get("features", [])

    def get_metadata(self, name: str) -> Dict[str, Any]:
        return self._metadata.get(name, {})

    @property
    def loaded_models(self) -> List[str]:
        return list(self._models.keys())


# Singleton instance
registry = ModelRegistry()

