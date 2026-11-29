"""Model loading and inference, kept separate from the API layer."""
import json
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is attempted before the model is loaded."""


class WineModel:
    def __init__(self, model_path=MODEL_PATH, metrics_path=METRICS_PATH):
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.pipeline = None
        self.metrics = {}

    @property
    def is_loaded(self):
        return self.pipeline is not None

    def load(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. Run: python -m src.train"
            )
        self.pipeline = joblib.load(self.model_path)
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text())

    @property
    def class_names(self):
        return self.metrics.get(
            "class_names", [str(c) for c in self.pipeline.classes_]
        )

    def predict(self, rows):
        """rows: list of feature lists, 13 values each, in training order."""
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded")
        X = np.asarray(rows, dtype=float)
        labels = self.pipeline.predict(X)
        probs = self.pipeline.predict_proba(X)
        names = self.class_names
        return [
            {
                "class_id": int(label),
                "class_name": names[int(label)],
                "confidence": round(float(p.max()), 4),
                "probabilities": {names[i]: round(float(v), 4) for i, v in enumerate(p)},
            }
            for label, p in zip(labels, probs)
        ]
