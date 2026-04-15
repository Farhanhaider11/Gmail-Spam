import json
import logging
import pickle
from pathlib import Path

import numpy as np

from app.services.preprocessing import preprocess_text

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "saved_models"
MODEL_PATH = MODEL_DIR / "spam_classifier.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.vectorizer = None

    def load(self) -> None:
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "Saved model artifacts were not found. Run the training script first."
            )

        with MODEL_PATH.open("rb") as model_file:
            self.model = pickle.load(model_file)

        with VECTORIZER_PATH.open("rb") as vectorizer_file:
            self.vectorizer = pickle.load(vectorizer_file)

        logger.info("Model artifacts loaded successfully.")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def predict(self, text: str) -> dict[str, float | str]:
        if not self.is_loaded:
            raise RuntimeError("Model service is not initialized.")

        processed_text = preprocess_text(text)
        vectorized = self.vectorizer.transform([processed_text])
        probabilities = self.model.predict_proba(vectorized)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = str(self.model.classes_[predicted_index])
        public_label = "spam" if predicted_label == "spam" else "not spam"

        return {
            "prediction": public_label,
            "confidence": round(float(probabilities[predicted_index]), 4),
        }

    def load_metrics(self) -> dict:
        if not METRICS_PATH.exists():
            return {}

        with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
            return json.load(metrics_file)


model_service = ModelService()
