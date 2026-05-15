import os
import json
import logging
from typing import Union, Optional, Dict, Any

import mlflow
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sklearn_pipeline: Optional[Any] = None
model_load_status: str = "pending"
model_load_error: Optional[str] = None

model_manifest: Optional[Dict[str, Any]] = None
model_manifest_status: str = "pending"

app = FastAPI()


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


def load_model_manifest(model_dir: str) -> Optional[Dict[str, Any]]:
    global model_manifest_status
    manifest_path = os.path.join(model_dir, "model_manifest.json")
    if not os.path.exists(manifest_path):
        model_manifest_status = "missing"
        logger.warning(f"Model manifest not found at: {manifest_path}")
        return None
    try:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        model_manifest_status = "loaded"
        logger.info(f"Successfully loaded model manifest from: {manifest_path}")
        return manifest
    except json.JSONDecodeError as e:
        model_manifest_status = "corrupted"
        logger.error(f"Model manifest is corrupted (invalid JSON): {e}")
        return None
    except Exception as e:
        model_manifest_status = "error"
        logger.error(f"Failed to load model manifest: {e}")
        return None


@app.on_event("startup")
async def load_model_and_manifest():
    global sklearn_pipeline, model_load_status, model_load_error
    global model_manifest, model_manifest_status

    candidate_paths = ["./model_for_production/", "/data/model_for_production/"]
    loaded_path = None

    for path in candidate_paths:
        try:
            sklearn_pipeline = mlflow.sklearn.load_model(path)
            loaded_path = path
            model_load_status = "loaded"
            logger.info(f"Successfully loaded model from: {path}")
            break
        except Exception as e:
            logger.warning(f"Failed to load model from {path}: {e}")

    if loaded_path is None:
        sklearn_pipeline = None
        model_load_status = "failed"
        model_load_error = "Model could not be loaded from any candidate path"
        logger.error(model_load_error)
        model_manifest_status = "missing"
        return

    model_manifest = load_model_manifest(loaded_path)


def predict_pipeline(data_sample):
    if sklearn_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Model not available",
                "status": model_load_status,
                "detail": model_load_error,
            },
        )
    pred_sample = sklearn_pipeline.predict(data_sample)
    return pred_sample


@app.get("/info")
def get_app_info():
    """
    -------
    Returns
    -------
    dict_info : dict
        a dictionary with info to be sent as a response to get request
    """
    dict_info = {"app_name": settings.app_name, "version": settings.version}
    if model_manifest is not None:
        dict_info["model"] = {
            "status": model_manifest_status,
            "model_version": model_manifest.get("model_version"),
            "run_id": model_manifest.get("run_id"),
            "export_time": model_manifest.get("export_time"),
            "model_name": model_manifest.get("model_name"),
            "model_uuid": model_manifest.get("model_uuid"),
            "model_size_bytes": model_manifest.get("model_size_bytes"),
            "utc_time_created": model_manifest.get("utc_time_created"),
            "feature_order": model_manifest.get("feature_order"),
            "file_hash": model_manifest.get("file_hash"),
            "dependencies": model_manifest.get("dependencies"),
        }
    else:
        dict_info["model"] = {"status": model_manifest_status}
    return dict_info


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem):
    """
    ---------
    Arguments
    ---------
    wpd_item : object
        an object of type WaterPotabilityDataItem

    -------
    Returns
    -------
    pred_dict : dict
        a dictionary of prediction to be sent as a response to post request
    """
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
