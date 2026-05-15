import json
import os
from typing import Dict, List

import numpy as np

from prediction.schemas import WaterPotabilityDataItem

FEATURE_STATS_PATH_LOCAL = "./model_for_production/feature_stats.json"
FEATURE_STATS_PATH_DOCKER = "/data/model_for_production/feature_stats.json"


def _load_feature_stats() -> Dict:
    for path in [FEATURE_STATS_PATH_LOCAL, FEATURE_STATS_PATH_DOCKER]:
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
    raise FileNotFoundError("feature_stats.json not found in any expected location")


_feature_stats = _load_feature_stats()
FEATURE_ORDER: List[str] = _feature_stats["feature_order"]


def item_to_feature_array(item: WaterPotabilityDataItem) -> np.ndarray:
    item_dict = item.model_dump()
    feature_values = [item_dict[feature_name] for feature_name in FEATURE_ORDER]
    return np.array(feature_values, dtype=np.float64).reshape(1, -1)


def build_prediction_response(prediction: np.ndarray) -> Dict[str, int]:
    return {"Potability": int(prediction[0])}
