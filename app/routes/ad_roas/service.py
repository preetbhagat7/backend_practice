import torch
import joblib
import numpy as np
from typing import Dict, Any
from app.config import MODEL_DIR
from .forecaster import ROASOnlyForecaster
from .types import AdForecastRequest


class AdRoasService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.encoders = None
        self.scaler_roas = None
        self.scaler_spend = None
        self.scaler_static = None

    def load_model(self):
        artifacts_path = MODEL_DIR / "preprocessing_artifacts.pkl"
        weights_path = MODEL_DIR / "roas_forecaster_weights.pth"

        if not artifacts_path.exists() or not weights_path.exists():
            return

        artifacts = joblib.load(artifacts_path)
        self.encoders = artifacts["encoders"]
        self.scaler_roas = artifacts["scaler_roas"]
        self.scaler_spend = artifacts["scaler_spend"]
        self.scaler_static = artifacts["scaler_static"]

        vocab_sizes = [
            len(self.encoders[col].classes_)
            for col in ["audience_clean", "funnel", "destination", "form_factor"]
        ]

        self.model = ROASOnlyForecaster(vocab_sizes=vocab_sizes).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def predict(self, req: AdForecastRequest) -> Dict[str, Any]:
        if self.model is None:
            self.load_model()

        if self.model is None:
            raise RuntimeError("Model or artifacts not found in ml_models directory")

        static_cat = [
            self.encoders["audience_clean"].transform([req.audience])[0],
            self.encoders["funnel"].transform([req.funnel])[0],
            self.encoders["destination"].transform([req.destination])[0],
            self.encoders["form_factor"].transform([req.form_factor])[0]
        ]
        static_num = self.scaler_static.transform([[req.budget]])[0]

        static_cat_t = torch.tensor([static_cat], dtype=torch.long).to(self.device)
        static_num_t = torch.tensor([static_num], dtype=torch.float32).to(self.device)

        roas_2d = [[r] for r in req.initial_roas_timeline]
        spend_2d = [[s] for s in req.initial_spend_timeline]

        scaled_roas = self.scaler_roas.transform(roas_2d).tolist()
        scaled_spend = self.scaler_spend.transform(spend_2d).tolist()

        context = np.hstack((scaled_roas, scaled_spend))
        context = context[-30:]

        if len(context) < 30:
            pad_len = 30 - len(context)
            padding = np.zeros((pad_len, 2))
            context = np.vstack((padding, context))

        dynamic_x_t = torch.tensor([context], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            pred = self.model(static_cat_t, static_num_t, dynamic_x_t)

        pred_scaled = pred.cpu().numpy().reshape(-1, 1)
        real_roas_arr = self.scaler_roas.inverse_transform(pred_scaled).flatten()

        return {"forecasted_roas": [max(0.0, float(r)) for r in real_roas_arr]}


ad_roas_service = AdRoasService()
