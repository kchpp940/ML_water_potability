import os
import logging
from typing import Union, List, Optional

import mlflow
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from config import settings

try:
    path_mlflow_model = "./model_for_production/"
    sklearn_pipeline = mlflow.sklearn.load_model(path_mlflow_model)
except:
    path_mlflow_model = "/data/model_for_production/"
    sklearn_pipeline = mlflow.sklearn.load_model(path_mlflow_model)

app = FastAPI()
logging.basicConfig(level=logging.INFO)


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


class WaterPotabilityBatchRequest(BaseModel):
    samples: List[WaterPotabilityDataItem]


class SinglePredictionResult(BaseModel):
    index: int
    success: bool
    Potability: Optional[int] = None
    missing_fields_count: int
    error_message: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    total_samples: int
    successful: int
    failed: int
    results: List[SinglePredictionResult]


FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]


def item_to_array(wpd_item: WaterPotabilityDataItem) -> np.ndarray:
    """
    Convert WaterPotabilityDataItem to numpy array.
    None values are converted to NaN.
    
    ---------
    Arguments
    ---------
    wpd_item : WaterPotabilityDataItem
        a single water quality sample

    -------
    Returns
    -------
    arr : np.ndarray
        a numpy array of shape (1, 9) with float64 dtype
    """
    def to_float(v):
        if v is None:
            return np.nan
        return float(v)
    
    return np.array(
        [
            to_float(wpd_item.ph),
            to_float(wpd_item.Hardness),
            to_float(wpd_item.Solids),
            to_float(wpd_item.Chloramines),
            to_float(wpd_item.Sulfate),
            to_float(wpd_item.Conductivity),
            to_float(wpd_item.Organic_carbon),
            to_float(wpd_item.Trihalomethanes),
            to_float(wpd_item.Turbidity),
        ],
        dtype=np.float64
    ).reshape(1, -1)


def count_missing_fields(wpd_item: WaterPotabilityDataItem) -> int:
    """
    Count the number of missing (None or NaN) fields in the sample.
    
    ---------
    Arguments
    ---------
    wpd_item : WaterPotabilityDataItem
        a single water quality sample

    -------
    Returns
    -------
    missing_count : int
        number of missing fields
    """
    missing_count = 0
    values = [
        wpd_item.ph, wpd_item.Hardness, wpd_item.Solids,
        wpd_item.Chloramines, wpd_item.Sulfate, wpd_item.Conductivity,
        wpd_item.Organic_carbon, wpd_item.Trihalomethanes, wpd_item.Turbidity
    ]
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            missing_count += 1
    return missing_count


def predict_single_internal(wpd_item: WaterPotabilityDataItem) -> int:
    """
    Internal function to predict water potability for a single sample.
    Shared by both /predict and /predict/batch endpoints.
    
    ---------
    Arguments
    ---------
    wpd_item : WaterPotabilityDataItem
        a single water quality sample

    -------
    Returns
    -------
    prediction : int
        0 (not potable) or 1 (potable)
    """
    wpd_arr = item_to_array(wpd_item)
    logging.info("data sample: %s", wpd_arr)
    pred_sample = predict_pipeline(wpd_arr)
    logging.info("Potability prediction: %s", pred_sample)
    return int(pred_sample[0])


def predict_pipeline(data_sample):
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
    return dict_info


@app.post("/predict")
def predict(wpd_item: WaterPotabilityDataItem):
    """
    Predict water potability for a single sample.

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
    prediction = predict_single_internal(wpd_item)
    pred_dict = {"Potability": prediction}
    return pred_dict


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: WaterPotabilityBatchRequest):
    """
    Predict water potability for multiple samples in batch.

    Each sample is processed in isolation using the same logic as /predict.
    A bad sample only marks that specific sample as failed, while other
    samples continue to be processed.

    ---------
    Arguments
    ---------
    request : WaterPotabilityBatchRequest
        a batch request containing multiple water quality samples

    -------
    Returns
    -------
    response : BatchPredictionResponse
        a response containing predictions for all samples,
        including missing field counts and error messages
    """
    results: List[SinglePredictionResult] = []
    successful = 0
    failed = 0
    
    for index, sample in enumerate(request.samples):
        missing_count = count_missing_fields(sample)
        
        try:
            prediction = predict_single_internal(sample)
            result = SinglePredictionResult(
                index=index,
                success=True,
                Potability=prediction,
                missing_fields_count=missing_count,
                error_message=None
            )
            successful += 1
            
        except Exception as e:
            logging.error("Batch - Sample %d error: %s", index, str(e))
            result = SinglePredictionResult(
                index=index,
                success=False,
                Potability=None,
                missing_fields_count=missing_count,
                error_message=str(e)
            )
            failed += 1
        
        results.append(result)
    
    return BatchPredictionResponse(
        total_samples=len(request.samples),
        successful=successful,
        failed=failed,
        results=results
    )
