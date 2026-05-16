import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


DEFAULT_FEATURE_ORDER = [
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


def compute_feature_stats(
    df: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
    percentiles: Optional[List[float]] = None,
) -> Dict:
    if percentiles is None:
        percentiles = [0.01, 0.05, 0.25, 0.75, 0.95, 0.99]

    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != "Potability"]

    feature_order = [col for col in DEFAULT_FEATURE_ORDER if col in feature_columns]
    feature_order += [col for col in feature_columns if col not in feature_order]

    features = {}
    for col in feature_order:
        series = df[col]
        clean_series = series.dropna()

        stats = {
            "count": int(series.shape[0]),
            "nan_count": int(series.isna().sum()),
            "nan_ratio": float(series.isna().sum() / series.shape[0]),
            "mean": float(clean_series.mean()) if len(clean_series) > 0 else 0.0,
            "median": float(clean_series.median()) if len(clean_series) > 0 else 0.0,
            "std": float(clean_series.std()) if len(clean_series) > 1 else 0.0,
            "min": float(clean_series.min()) if len(clean_series) > 0 else 0.0,
            "max": float(clean_series.max()) if len(clean_series) > 0 else 0.0,
        }

        if len(clean_series) > 0:
            percentiles_dict = {}
            for p in percentiles:
                key = str(int(p * 100))
                percentiles_dict[key] = float(clean_series.quantile(p))
            stats["percentiles"] = percentiles_dict

            p1 = stats["percentiles"].get("1", stats["min"])
            p99 = stats["percentiles"].get("99", stats["max"])
            stats["common_range_low"] = p1
            stats["common_range_high"] = p99

        features[col] = stats

    return {
        "feature_order": feature_order,
        "num_features": len(feature_order),
        "features": features,
    }


def compute_feature_stats_from_csv(
    csv_path: str,
    feature_columns: Optional[List[str]] = None,
    percentiles: Optional[List[float]] = None,
) -> Dict:
    df = pd.read_csv(csv_path)
    return compute_feature_stats(df, feature_columns, percentiles)


def save_feature_stats(stats: Dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


def load_feature_stats(stats_path: str) -> Dict:
    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)
