import logging
from typing import Optional

import mlflow
import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH_LOCAL = "./model_for_production/"
MODEL_PATH_DOCKER = "/data/model_for_production/"


class PredictionService:
    _instance: Optional["PredictionService"] = None
    _model = None
    _model_loaded: bool = False
    _load_error: Optional[str] = None

    def __new__(cls) -> "PredictionService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self) -> None:
        for path in [MODEL_PATH_LOCAL, MODEL_PATH_DOCKER]:
            try:
                self._model = mlflow.sklearn.load_model(path)
                self._model_loaded = True
                self._load_error = None
                logger.info(f"Model loaded successfully from {path}")
                return
            except Exception as e:
                logger.warning(f"Failed to load model from {path}: {e}")
                continue
        self._model_loaded = False
        self._load_error = "Failed to load model from any expected path"
        logger.error(self._load_error)

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def model(self):
        return self._model

    def get_status(self) -> dict:
        return {
            "model_loaded": self._model_loaded,
            "load_error": self._load_error,
        }

    def predict(self, data_sample: np.ndarray) -> np.ndarray:
        if not self._model_loaded:
            raise RuntimeError("Model is not available")
        logger.info(f"data sample: {data_sample}")
        prediction = self._model.predict(data_sample)
        logger.info(f"Potability prediction: {prediction}")
        return prediction


def get_prediction_service() -> PredictionService:
    return PredictionService()
