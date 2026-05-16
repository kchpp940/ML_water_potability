from dataclasses import dataclass, field
from typing import List


@dataclass
class PreflightConfig:
    target_column: str = "Potability"
    feature_columns: List[str] = field(default_factory=lambda: [
        "ph",
        "Hardness",
        "Solids",
        "Chloramines",
        "Sulfate",
        "Conductivity",
        "Organic_carbon",
        "Trihalomethanes",
        "Turbidity",
    ])
    max_missing_ratio: float = 0.5
    mlflow_dir: str = "mlruns"
    enabled: bool = True


preflight_config = PreflightConfig()
