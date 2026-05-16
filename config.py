from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Water Potability API"
    version: str = "2024.02.07"

    model_package_path: str = "./model_for_production/"
    model_package_fallback_path: str = "/data/model_for_production/"

    validate_model_on_startup: bool = True
    fail_model_validation_on_warnings: bool = False


settings = Settings()
