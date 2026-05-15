import os
import json
import yaml
import hashlib
import shutil
import argparse
from datetime import datetime


def calculate_file_hash(file_path, algorithm="sha256"):
    hash_obj = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def generate_model_manifest(
    dir_model_for_prod,
    model_version,
    run_id,
    feature_names,
    file_mlmodel="MLmodel",
    file_requirements="requirements.txt",
):
    file_mlmodel_path = os.path.join(dir_model_for_prod, file_mlmodel)
    file_requirements_path = os.path.join(dir_model_for_prod, file_requirements)
    file_model_pkl = os.path.join(dir_model_for_prod, "model.pkl")

    with open(file_mlmodel_path, "r") as f:
        mlmodel_data = yaml.safe_load(f)

    dependencies = []
    if os.path.exists(file_requirements_path):
        with open(file_requirements_path, "r") as f:
            dependencies = [
                line.strip() for line in f if line.strip() and not line.startswith("#")
            ]

    model_hash = None
    if os.path.exists(file_model_pkl):
        model_hash = calculate_file_hash(file_model_pkl)

    manifest = {
        "model_version": model_version,
        "run_id": run_id,
        "export_time": datetime.utcnow().isoformat() + "Z",
        "model_name": mlmodel_data.get("artifact_path", ""),
        "model_uuid": mlmodel_data.get("model_uuid", ""),
        "model_size_bytes": mlmodel_data.get("model_size_bytes", 0),
        "utc_time_created": mlmodel_data.get("utc_time_created", ""),
        "file_hash": {
            "model.pkl": model_hash,
            "algorithm": "sha256",
        },
        "feature_order": feature_names,
        "dependencies": {
            "python_version": mlmodel_data.get("flavors", {})
            .get("python_function", {})
            .get("python_version", ""),
            "sklearn_version": mlmodel_data.get("flavors", {})
            .get("sklearn", {})
            .get("sklearn_version", ""),
            "mlflow_version": mlmodel_data.get("mlflow_version", ""),
            "requirements": dependencies,
        },
    }

    manifest_path = os.path.join(dir_model_for_prod, "model_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated model manifest at: {manifest_path}")
    return manifest


def get_model_for_prod(ARGS):
    feature_names = [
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

    dir_reg_models = os.path.join(ARGS.dir_mlflow_logs, "models", ARGS.model_name)
    print(dir_reg_models)
    list_versions = [
        version
        for version in os.listdir(dir_reg_models)
        if os.path.isdir(os.path.join(dir_reg_models, version))
    ]
    print(list_versions)
    version_base = list_versions[0].split("-")[0]
    num_versions = len(list_versions)
    latest_version = f"{version_base}-{num_versions}"
    file_yaml = os.path.join(dir_reg_models, latest_version, "meta.yaml")
    with open(file_yaml, "r") as file_hd:
        dict_yaml = yaml.safe_load(file_hd)
    target_model_for_prod = dict_yaml["storage_location"].replace("file://", "")
    run_id = dict_yaml.get("run_id", "")
    print(target_model_for_prod)

    list_files_for_prod = os.listdir(target_model_for_prod)
    for _file in list_files_for_prod:
        shutil.copy2(
            os.path.join(target_model_for_prod, _file), ARGS.dir_model_for_prod
        )

    print(
        f"Copied the following files: f{str(list_files_for_prod)} to directory {ARGS.dir_model_for_prod}"
    )

    generate_model_manifest(
        ARGS.dir_model_for_prod,
        model_version=latest_version,
        run_id=run_id,
        feature_names=feature_names,
    )

    return


def main():
    model_name = "water_potability"
    dir_mlflow_logs = "mlruns"
    dir_model_for_prod = "model_for_production"

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--model_name",
        default=model_name,
        type=str,
        help="for which model should the latest registered model should be picked for production",
    )
    parser.add_argument(
        "--dir_mlflow_logs",
        default=dir_mlflow_logs,
        type=str,
        help="full path to directory containing mlflow logs",
    )
    parser.add_argument(
        "--dir_model_for_prod",
        default=dir_model_for_prod,
        type=str,
        help="directory for model to be used for production",
    )

    ARGS, unparsed = parser.parse_known_args()
    get_model_for_prod(ARGS)
    return


if __name__ == "__main__":
    main()
