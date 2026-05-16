from typing import Dict, Union
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Water Potability API"
    version: str = "2024.02.07"

    model_dir: str = "./model_for_production/"
    dataset_path: str = "dataset/water_potability.csv"
    api_port: int = 5000

    default_sample: Dict[str, Union[float, None]] = {
        "ph": 7.0,
        "Hardness": 196.0,
        "Solids": 20500.0,
        "Chloramines": 7.2,
        "Sulfate": 335.0,
        "Conductivity": 425.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    }

    class Config:
        env_file = ".env"


settings = Settings()


TROUBLESHOOTING_GUIDE = {
    "model_not_found": {
        "symptom": "Model not found or cannot load",
        "causes": [
            "model_for_production/ directory is empty or missing",
            "MLflow model artifacts not exported correctly",
            "File permissions issue",
        ],
        "solutions": [
            "Run: python get_model_for_production.py",
            "Check that mlruns/ directory contains trained models",
            "Verify model.pkl exists in model_for_production/",
        ],
    },
    "port_in_use": {
        "symptom": "Port 5000 is already in use",
        "causes": [
            "Another process is using port 5000",
            "Previous uvicorn instance didn't shut down properly",
        ],
        "solutions": [
            "Find the process: lsof -i :5000",
            "Kill the process: kill -9 <PID>",
        ],
    },
    "dataset_missing": {
        "symptom": "Dataset file not found",
        "causes": [
            "dataset/water_potability.csv is missing",
            "Wrong dataset path configuration",
        ],
        "solutions": [
            "Download dataset to dataset/water_potability.csv",
            "Check dataset path in config.py",
        ],
    },
    "dependency_error": {
        "symptom": "ImportError or ModuleNotFoundError",
        "causes": [
            "Python dependencies not installed",
            "Virtual environment not activated",
            "Wrong Python version",
        ],
        "solutions": [
            "Install dependencies: pip install -r requirements.txt",
            "Activate virtual environment",
            "Use Python 3.8+",
        ],
    },
}
