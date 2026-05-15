import logging

from fastapi import FastAPI, HTTPException

from config import settings
from prediction import (
    PredictionResponse,
    PredictionService,
    WaterPotabilityDataItem,
    build_prediction_response,
    get_prediction_service,
    item_to_feature_array,
)

logging.basicConfig(level=logging.INFO)

app = FastAPI()

prediction_service: PredictionService | None = None


@app.on_event("startup")
async def on_startup():
    global prediction_service
    prediction_service = get_prediction_service()


@app.get("/info")
def get_app_info():
    return {
        "app_name": settings.app_name,
        "version": settings.version,
        "model_status": prediction_service.get_status() if prediction_service else {
            "model_loaded": False,
            "load_error": "Service not initialized",
        },
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(wpd_item: WaterPotabilityDataItem):
    if prediction_service is None or not prediction_service.model_loaded:
        error_detail = prediction_service.load_error if prediction_service else "Service not initialized"
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available: {error_detail}",
        )
    feature_array = item_to_feature_array(wpd_item)
    prediction = prediction_service.predict(feature_array)
    return build_prediction_response(prediction)
