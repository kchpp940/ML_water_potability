import argparse
import os
import shutil
import sys
from typing import Dict, Optional, Tuple

import yaml

from model_package import (
    ModelPackage,
    compute_feature_stats_from_csv,
    validate_package,
)


def find_latest_mlflow_model(
    mlflow_logs_dir: str, model_name: str
) -> Tuple[str, str, str]:
    models_dir = os.path.join(mlflow_logs_dir, "models", model_name)
    if not os.path.isdir(models_dir):
        raise FileNotFoundError(f"MLflow model directory not found: {models_dir}")

    version_dirs = []
    for entry in os.listdir(models_dir):
        entry_path = os.path.join(models_dir, entry)
        if os.path.isdir(entry_path) and entry.startswith("version-"):
            try:
                version_num = int(entry.split("-")[1])
                version_dirs.append((version_num, entry_path))
            except (IndexError, ValueError):
                continue

    if not version_dirs:
        raise FileNotFoundError(f"No model versions found in {models_dir}")

    version_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_version_num, latest_version_dir = version_dirs[0]

    meta_yaml_path = os.path.join(latest_version_dir, "meta.yaml")
    if not os.path.exists(meta_yaml_path):
        raise FileNotFoundError(f"meta.yaml not found in {latest_version_dir}")

    with open(meta_yaml_path, "r") as f:
        meta = yaml.safe_load(f)

    storage_location = meta.get("storage_location", "").replace("file://", "")
    if not storage_location or not os.path.isdir(storage_location):
        raise FileNotFoundError(f"Invalid storage location in meta.yaml: {storage_location}")

    run_id = meta.get("run_id", "")
    version_str = f"version-{latest_version_num}"

    return storage_location, version_str, run_id


def export_model_package(
    mlflow_logs_dir: str,
    model_name: str,
    output_dir: str,
    dataset_csv_path: Optional[str] = None,
    description: str = "",
    metrics: Optional[Dict[str, float]] = None,
    tags: Optional[Dict[str, str]] = None,
) -> str:
    print(f"Starting model package export for: {model_name}")
    print(f"MLflow logs directory: {mlflow_logs_dir}")

    source_model_dir, model_version, run_id = find_latest_mlflow_model(
        mlflow_logs_dir, model_name
    )
    print(f"Found latest model: version={model_version}, run_id={run_id}")
    print(f"Model source directory: {source_model_dir}")

    feature_stats = None
    if dataset_csv_path and os.path.exists(dataset_csv_path):
        print(f"Computing feature statistics from: {dataset_csv_path}")
        feature_stats = compute_feature_stats_from_csv(dataset_csv_path)
        print(f"Computed stats for {feature_stats['num_features']} features")
    else:
        print("No dataset provided, skipping feature stats generation")

    if os.path.exists(output_dir):
        print(f"Cleaning existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    print(f"Creating model package in: {output_dir}")
    package = ModelPackage.create(
        source_model_dir=source_model_dir,
        output_dir=output_dir,
        model_name=model_name,
        model_version=model_version,
        mlflow_run_id=run_id,
        description=description,
        feature_stats=feature_stats,
        metrics=metrics,
        tags=tags,
    )

    print("Validating model package...")
    is_valid, errors = validate_package(output_dir)
    if not is_valid:
        print("Validation failed:")
        for error in errors:
            print(f"  - {error}")
        raise ValueError("Model package validation failed")

    print("Model package validation passed")
    print(f"Successfully exported model package: {output_dir}")
    print(f"  Model name: {package.manifest.model_name}")
    print(f"  Model version: {package.manifest.model_version}")
    print(f"  Created at: {package.manifest.created_at}")
    print(f"  Files included: {[f.filename for f in package.manifest.files]}")

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Export MLflow model to production package",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model_name",
        default="water_potability",
        type=str,
        help="Name of the registered MLflow model",
    )
    parser.add_argument(
        "--dir_mlflow_logs",
        default="mlruns",
        type=str,
        help="Path to MLflow logs directory",
    )
    parser.add_argument(
        "--dir_model_for_prod",
        default="model_for_production",
        type=str,
        help="Output directory for the production model package",
    )
    parser.add_argument(
        "--dataset_csv",
        default="dataset/water_potability.csv",
        type=str,
        help="Path to dataset CSV for computing feature stats (optional)",
    )
    parser.add_argument(
        "--description",
        default="Water potability classification model",
        type=str,
        help="Description of the model package",
    )

    args, _ = parser.parse_known_args()

    try:
        export_model_package(
            mlflow_logs_dir=args.dir_mlflow_logs,
            model_name=args.model_name,
            output_dir=args.dir_model_for_prod,
            dataset_csv_path=args.dataset_csv,
            description=args.description,
        )
    except Exception as e:
        print(f"Error exporting model package: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
