import os
import logging
from typing import Union, Optional, List, Dict, Any

import mlflow
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import settings
from model_package import validate_model_package

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

sklearn_pipeline = None
path_mlflow_model: Optional[str] = None
model_validation_status: Dict[str, Any] = {
    "is_valid": False,
    "model_loaded": False,
    "errors": [],
    "warnings": [],
    "model_path": None,
    "error_message": None,
}


class ModelStatus(BaseModel):
    model_config = {"protected_namespaces": ()}

    is_valid: bool
    model_loaded: bool
    model_path: Optional[str] = None
    errors: List[str] = []
    warnings: List[str] = []
    error_message: Optional[str] = None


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


def initialize_model() -> None:
    global sklearn_pipeline, path_mlflow_model, model_validation_status

    possible_paths = [settings.model_package_path, settings.model_package_fallback_path]
    last_error_msg = None

    for model_path in possible_paths:
        if not os.path.exists(model_path):
            continue

        logger.info(f"Found model directory at: {model_path}")

        if settings.validate_model_on_startup:
            logger.info("Validating model package...")
            is_valid, errors, warnings = validate_model_package(model_path)

            if not is_valid:
                error_msg_parts = ["Model package validation failed:"]
                if errors:
                    error_msg_parts.append("Errors: " + "; ".join(errors))
                if warnings:
                    error_msg_parts.append("Warnings: " + "; ".join(warnings))
                last_error_msg = " ".join(error_msg_parts)
                logger.error(last_error_msg)

                model_validation_status.update({
                    "is_valid": False,
                    "model_loaded": False,
                    "errors": errors,
                    "warnings": warnings,
                    "model_path": model_path,
                    "error_message": last_error_msg,
                })
                continue

            if warnings:
                logger.warning("Model package has warnings:")
                for w in warnings:
                    logger.warning(f"  - {w}")

            model_validation_status.update({
                "is_valid": True,
                "errors": errors,
                "warnings": warnings,
                "model_path": model_path,
            })
        else:
            model_validation_status.update({
                "is_valid": True,
                "model_path": model_path,
            })

        try:
            sklearn_pipeline = mlflow.sklearn.load_model(model_path)
            path_mlflow_model = model_path
            model_validation_status["model_loaded"] = True
            model_validation_status["error_message"] = None
            logger.info("Model loaded successfully")
            return
        except Exception as e:
            last_error_msg = f"Failed to load model: {str(e)}"
            logger.error(last_error_msg)
            model_validation_status.update({
                "model_loaded": False,
                "error_message": last_error_msg,
            })
            sklearn_pipeline = None
            path_mlflow_model = None
            continue

    if last_error_msg is None:
        last_error_msg = (
            "Model directory not found in any of the expected locations: "
            f"{possible_paths}"
        )
        logger.error(last_error_msg)
        model_validation_status["error_message"] = last_error_msg

    logger.warning("Model initialization failed. Service will start without model.")


initialize_model()


def predict_pipeline(data_sample: np.ndarray) -> np.ndarray:
    """
    ---------
    Arguments
    ---------
    data_sample : np.array
        a numpy array of shape (num_samples, num_feats)

    -------
    Returns
    -------
    pred_sample : np.array
        a numpy array of shape (num_samples) with predictions
    """
    if sklearn_pipeline is None:
        raise RuntimeError("Model is not available")
    pred_sample = sklearn_pipeline.predict(data_sample)
    return pred_sample


@app.get("/info")
def get_app_info() -> Dict[str, Any]:
    """
    -------
    Returns
    -------
    dict_info : dict
        a dictionary with info to be sent as a response to get request
    """
    dict_info = {
        "app_name": settings.app_name,
        "version": settings.version,
        "model_status": model_validation_status,
    }
    return dict_info


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem) -> Dict[str, Any]:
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
    if sklearn_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Model unavailable",
                "message": model_validation_status.get("error_message") or "Model is not loaded",
                "model_status": model_validation_status,
            }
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

    try:
        pred_sample = predict_pipeline(wpd_arr)
        logger.info("Potability prediction: %s", pred_sample)
        return {"Potability": int(pred_sample)}
    except Exception as e:
        logger.error("Prediction failed: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Prediction failed",
                "message": str(e),
            }
        )
