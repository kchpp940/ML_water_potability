from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Water Potability API"
    version: str = "2024.02.07"
    mlflow_model_path: str = "./model_for_production/"

    class Config:
        env_file = ".env"


settings = Settings()
