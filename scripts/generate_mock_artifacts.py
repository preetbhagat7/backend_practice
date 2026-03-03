import torch
import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sys
import os

sys.path.append(os.getcwd())

from app.routes.ad_roas.forecaster import ROASOnlyForecaster

def generate_mock_artifacts():
    ml_models_dir = Path("ml_models")
    ml_models_dir.mkdir(exist_ok=True)

    print("--- Starting Artifact Generation ---")

    encoders = {
        "audience_clean": LabelEncoder().fit(["Broad", "Retargeting", "Lookalike", "Interests"]),
        "funnel": LabelEncoder().fit(["TOFU", "MOFU", "BOFU"]),
        "destination": LabelEncoder().fit(["Website", "App", "Store", "Messenger"]),
        "form_factor": LabelEncoder().fit(["Video", "Image", "Carousel", "Story"])
    }

    scaler_roas = StandardScaler().fit(np.random.rand(100, 1) * 5)
    scaler_spend = StandardScaler().fit(np.random.rand(100, 1) * 1000)
    scaler_static = StandardScaler().fit(np.random.rand(100, 1) * 5000)

    artifacts = {
        "encoders": encoders,
        "scaler_roas": scaler_roas,
        "scaler_spend": scaler_spend,
        "scaler_static": scaler_static
    }
    joblib.dump(artifacts, ml_models_dir / 'preprocessing_artifacts.pkl')
    print(f"DONE: {ml_models_dir / 'preprocessing_artifacts.pkl'}")

    vocab_sizes = [len(encoders[col].classes_) for col in ["audience_clean", "funnel", "destination", "form_factor"]]
    model = ROASOnlyForecaster(vocab_sizes=vocab_sizes)
    
    torch.save(model.state_dict(), ml_models_dir / 'roas_forecaster_weights.pth')
    print(f"DONE: {ml_models_dir / 'roas_forecaster_weights.pth'}")

if __name__ == "__main__":
    generate_mock_artifacts()
