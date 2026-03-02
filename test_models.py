"""Quick test to check model features and registry."""
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "ml_models"

# Load and inspect models
for model_file in MODEL_DIR.glob("*.pkl"):
    print(f"\n📦 Loading {model_file.name}...")
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    
    print(f"   Model type: {type(model).__name__}")
    if hasattr(model, 'feature_names_in_'):
        print(f"   Features ({len(model.feature_names_in_)}): {list(model.feature_names_in_)}")
    else:
        print(f"   ⚠️  No feature_names_in_ attribute!")
    
    if hasattr(model, 'predict_proba'):
        print(f"   Type: Classification")
    else:
        print(f"   Type: Regression")
