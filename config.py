from pydantic_settings import BaseSettings
from typing import Dict, List, Union


class Settings(BaseSettings):
    app_name: str = "Water Potability API"
    version: str = "2024.02.07"

    host: str = "0.0.0.0"
    port: int = 5000

    model_dir_local: str = "./model_for_production/"
    model_dir_docker: str = "/data/model_for_production/"
    model_name: str = "water_potability"

    dataset_path: str = "dataset/water_potability.csv"
    mlflow_logs_dir: str = "mlruns"

    default_sample: Dict[str, Union[float, None]] = {
        "ph": 7.0,
        "Hardness": 195.0,
        "Solids": 22000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 65.0,
        "Turbidity": 4.0,
    }

    feature_names: List[str] = [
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

    @property
    def predict_endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/predict"

    @property
    def info_endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/info"


settings = Settings()
