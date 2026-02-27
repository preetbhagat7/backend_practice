import pickle
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Centralized store for all loaded ML models.
    Models are loaded once at startup and served from memory.
    """

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._features: Dict[str, List[str]] = {}

    def load_model(self, name: str, file_path: str) -> None:
        """Load a .pkl model file into the registry."""
        try:
            with open(file_path, "rb") as f:
                model = pickle.load(f)

            self._models[name] = model
            self._features[name] = list(
                getattr(model, "feature_names_in_", [])
            )

            size_kb = round(
                __import__("os").path.getsize(file_path) / 1024, 1
            )
            logger.info(
                f"✅ Model '{name}' loaded ({size_kb} KB, "
                f"{len(self._features[name])} features)"
            )
        except Exception as e:
            logger.error(f"❌ Failed to load model '{name}' from {file_path}: {e}")
            raise

    def get_model(self, name: str) -> Any:
        """Get a loaded model by name."""
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found in registry")
        return self._models[name]

    def get_features(self, name: str) -> List[str]:
        """Get the expected feature names for a model."""
        return self._features.get(name, [])

    def is_ready(self) -> bool:
        """True if at least one model is loaded."""
        return len(self._models) > 0

    @property
    def loaded_models(self) -> List[str]:
        """List of all model names currently in memory."""
        return list(self._models.keys())


# Singleton — import this everywhere
registry = ModelRegistry()
