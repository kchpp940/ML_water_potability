import os
import logging
from typing import Union, Optional, Tuple

import mlflow
import numpy as np
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

sklearn_pipeline = None
model_load_error: Optional[str] = None


class WaterPotabilityDataItem(BaseModel):
    ph: Union[float, None] = np.nan
    Hardness: Union[float, None] = np.nan
    Solids: Union[float, None] = np.nan
    Chloramines: Union[float, None] = np.nan
    Sulfate: Union[float, None] = np.nan
    Conductivity: Union[float, None] = np.nan
    Organic_carbon: Union[float, None] = np.nan
    Trihalomethanes: Union[float, None] = np.nan
    Turbidity: Union[float, None] = np.nan


def load_model() -> Tuple[Optional[object], Optional[str]]:
    model_path = settings.mlflow_model_path
    logger.info("Attempting to load model from: %s", model_path)

    if not os.path.exists(model_path):
        error_msg = f"Model path does not exist: {model_path}"
        logger.error(error_msg)
        return None, error_msg

    if not os.path.isdir(model_path):
        error_msg = f"Model path is not a directory: {model_path}"
        logger.error(error_msg)
        return None, error_msg

    mlmodel_path = os.path.join(model_path, "MLmodel")
    if not os.path.exists(mlmodel_path):
        error_msg = f"MLmodel file not found in: {model_path}"
        logger.error(error_msg)
        return None, error_msg

    try:
        model = mlflow.sklearn.load_model(model_path)
        logger.info("Model loaded successfully from: %s", model_path)
        return model, None
    except Exception as e:
        error_msg = f"Failed to load model from {model_path}: {type(e).__name__}: {e}"
        logger.error(error_msg, exc_info=True)
        return None, error_msg


@app.on_event("startup")
async def startup_event():
    global sklearn_pipeline, model_load_error
    sklearn_pipeline, model_load_error = load_model()


def predict_pipeline(data_sample: np.ndarray) -> np.ndarray:
    if sklearn_pipeline is None:
        raise RuntimeError("Model is not available")
    pred_sample = sklearn_pipeline.predict(data_sample)
    return pred_sample


@app.get("/info")
def get_app_info():
    info = {
        "app_name": settings.app_name,
        "version": settings.version,
        "model_loaded": sklearn_pipeline is not None,
        "model_path": settings.mlflow_model_path,
    }
    if model_load_error:
        info["model_load_error"] = model_load_error
    return info


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem):
    if sklearn_pipeline is None:
        error_detail = {
            "error": "Model not available",
            "model_path": settings.mlflow_model_path,
            "details": model_load_error if model_load_error else "Unknown error",
        }
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=error_detail,
        )

    wpd_arr = np.array(
        [
            wpd_item.ph,
            wpd_item.Hardness,
            wpd_item.Solids,
            wpd_item.Chloramines,
            wpd_item.Sulfate,
            wpd_item.Conductivity,
            wpd_item.Organic_carbon,
            wpd_item.Trihalomethanes,
            wpd_item.Turbidity,
        ]
    ).reshape(1, -1)
    logger.info("data sample: %s", wpd_arr)
    pred_sample = predict_pipeline(wpd_arr)
    logger.info("Potability prediction: %s", pred_sample)
    pred_dict = {"Potability": int(pred_sample)}
    return pred_dict
