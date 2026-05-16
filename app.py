import logging
import os
from typing import Union

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from model_package import ModelPackage, load_package
from config import settings


def _resolve_model_path() -> str:
    candidate_paths = [
        "./model_for_production",
        "/data/model_for_production",
    ]
    for path in candidate_paths:
        if os.path.isdir(path):
            return path
    raise RuntimeError(
        f"Model package not found in any of: {candidate_paths}. "
        "Please ensure the model package is exported correctly."
    )


MODEL_PACKAGE_PATH = _resolve_model_path()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(f"Loading model package from: {MODEL_PACKAGE_PATH}")
try:
    model_package: ModelPackage = load_package(MODEL_PACKAGE_PATH)
    model_info = model_package.get_info()
    logger.info(f"Model loaded successfully: {model_info['model_name']} "
                f"version {model_info['model_version']}")
except Exception as e:
    logger.error(f"Failed to load model package: {e}")
    raise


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


app = FastAPI(title=settings.app_name, version=settings.version)


@app.get("/info")
def get_app_info():
    return {
        "app_name": settings.app_name,
        "version": settings.version,
        "model": model_package.get_info(),
    }


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem):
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

    logger.info("Input data: %s", wpd_arr)
    pred_sample = model_package.predict(wpd_arr)
    logger.info("Prediction result: %s", pred_sample)

    return {"Potability": int(pred_sample[0])}
