import os
import logging
from typing import Dict, Any, Union, Optional, Tuple

import mlflow
import numpy as np
from fastapi import FastAPI, HTTPException, status, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, field_validator, ValidationInfo

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

app = FastAPI()

sklearn_pipeline = None
model_load_error: Optional[str] = None


class WaterPotabilityDataItem(BaseModel):
    ph: Optional[float] = None
    Hardness: Optional[float] = None
    Solids: Optional[float] = None
    Chloramines: Optional[float] = None
    Sulfate: Optional[float] = None
    Conductivity: Optional[float] = None
    Organic_carbon: Optional[float] = None
    Trihalomethanes: Optional[float] = None
    Turbidity: Optional[float] = None

    @field_validator("*", mode="before")
    @classmethod
    def validate_numeric_fields(cls, v, info: ValidationInfo):
        field_name = info.field_name
        if v is None:
            return None
        try:
            num = float(v)
            if np.isnan(num):
                return None
            if np.isinf(num):
                raise ValueError(f"Field '{field_name}' has invalid infinite value")
            return num
        except (ValueError, TypeError):
            if isinstance(v, str):
                raise ValueError(f"Field '{field_name}' has invalid string value: '{v}'")
            raise ValueError(f"Field '{field_name}' has invalid type: {type(v).__name__}")


def create_error_response(error_type: str, message: str, details: Dict[str, Any] = None):
    response = {
        "error": error_type,
        "message": message,
    }
    if details:
        response["details"] = details
    return response


def check_all_fields_missing(data: Dict[str, Any]) -> bool:
    values = [data.get(name) for name in FEATURE_NAMES]
    return all(v is None for v in values)


def get_missing_fields_count(data: Dict[str, Any]) -> int:
    values = [data.get(name) for name in FEATURE_NAMES]
    return sum(1 for v in values if v is None)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    error_details = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err["loc"] if loc != "body") or "body"
        error_details.append({
            "field": field,
            "message": err["msg"],
            "type": err["type"]
        })
    
    return JSONResponse(
        status_code=400,
        content=create_error_response(
            "VALIDATION_ERROR",
            "Invalid request format or field values",
            {"validation_errors": error_details}
        )
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=create_error_response(
            "HTTP_ERROR",
            exc.detail
        )
    )


def validate_and_prepare_data(wpd_item: WaterPotabilityDataItem) -> np.ndarray:
    data_dict = wpd_item.dict()
    
    if check_all_fields_missing(data_dict):
        raise HTTPException(
            status_code=400,
            detail="All required fields are missing. Please provide at least one feature value."
        )
    
    missing_count = get_missing_fields_count(data_dict)
    if missing_count > 0:
        logger.warning(f"Request contains {missing_count} missing field(s)")
    
    features = []
    for feature_name in FEATURE_NAMES:
        value = data_dict.get(feature_name)
        if value is None:
            features.append(np.nan)
        else:
            features.append(value)
    
    return np.array(features).reshape(1, -1)


def load_model() -> Tuple[Optional[object], Optional[str]]:
    model_path = getattr(settings, 'mlflow_model_path', './model_for_production/')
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
    model_path = getattr(settings, 'mlflow_model_path', './model_for_production/')
    info = {
        "app_name": settings.app_name,
        "version": settings.version,
        "model_loaded": sklearn_pipeline is not None,
        "model_path": model_path,
    }
    if model_load_error:
        info["model_load_error"] = model_load_error
    return info


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem):
    if sklearn_pipeline is None:
        model_path = getattr(settings, 'mlflow_model_path', './model_for_production/')
        error_detail = {
            "error": "Model not available",
            "model_path": model_path,
            "details": model_load_error if model_load_error else "Unknown error",
        }
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=error_detail,
        )

    wpd_arr = validate_and_prepare_data(wpd_item)
    logger.info("data sample: %s", wpd_arr)
    pred_sample = predict_pipeline(wpd_arr)
    logger.info("Potability prediction: %s", pred_sample)
    
    missing_count = get_missing_fields_count(wpd_item.dict())
    response = {
        "Potability": int(pred_sample[0]),
        "missing_fields_count": missing_count
    }
    return response
