from enum import Enum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    LOCAL = "local"
    DOCKER = "docker"
    PRODUCTION = "production"


class TrainingConfig(BaseSettings):
    file_csv: str = "dataset/water_potability.csv"
    classifier_type: str = "ada_boost"
    imputer_type: str = "knn"
    preprocessor_type: str = "none"
    transformer_type: str = "none"
    is_train: int = 1
    is_pca: int = 0
    test_size: float = 0.1
    random_state: int = 4

    model_config = SettingsConfigDict(env_prefix="TRAINING_")


class ExportConfig(BaseSettings):
    model_name: str = "water_potability"
    dir_mlflow_logs: str = "mlruns"
    dir_model_for_prod: str = "model_for_production"

    model_config = SettingsConfigDict(env_prefix="EXPORT_")


class APIConfig(BaseSettings):
    host: str = "127.0.0.1"
    port: int = 5000
    reload: bool = True
    local_model_path: str = "./model_for_production/"
    docker_model_path: str = "/data/model_for_production/"
    production_model_path: str = "/data/model_for_production/"

    model_config = SettingsConfigDict(env_prefix="API_")


class TestConfig(BaseSettings):
    file_csv: str = "dataset/water_potability.csv"
    num_requests: int = 20
    api_url: str = "http://127.0.0.1:5000/predict"
    dir_mlflow_model: str = "model_for_production"

    model_config = SettingsConfigDict(env_prefix="TEST_")


class Settings(BaseSettings):
    app_name: str = "Water Potability API"
    version: str = "2024.02.07"
    environment: Environment = Environment.LOCAL

    training: TrainingConfig = Field(default_factory=TrainingConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    test: TestConfig = Field(default_factory=TestConfig)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_nested_delimiter="__",
    )


settings = Settings()
