import os
import sys
import yaml
import shutil
import argparse

from model_package import validate_model_package_or_raise


def get_model_for_prod(ARGS):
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
    print(target_model_for_prod)

    os.makedirs(ARGS.dir_model_for_prod, exist_ok=True)

    list_files_for_prod = os.listdir(target_model_for_prod)
    for _file in list_files_for_prod:
        shutil.copy2(
            os.path.join(target_model_for_prod, _file), ARGS.dir_model_for_prod
        )

    print(
        f"Copied the following files: {str(list_files_for_prod)} to directory {ARGS.dir_model_for_prod}"
    )

    print("\n" + "=" * 80)
    print("Running pre-release model package validation...")
    print("=" * 80)

    try:
        validate_model_package_or_raise(ARGS.dir_model_for_prod, fail_on_warnings=ARGS.fail_on_warnings)
        print("\n✅ Model package validation passed!")
        print("Model package is ready for production deployment.")
    except Exception as e:
        print("\n❌ Model package validation failed!")
        print(str(e))
        print("\nCleaning up incomplete model package...")
        shutil.rmtree(ARGS.dir_model_for_prod)
        print(f"Removed directory: {ARGS.dir_model_for_prod}")
        sys.exit(1)

    return


def main():
    model_name = "water_potability"
    dir_mlflow_logs = "mlruns"
    dir_model_for_prod = "model_for_production"
    fail_on_warnings = 0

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
    parser.add_argument(
        "--fail_on_warnings",
        default=fail_on_warnings,
        type=int,
        choices=[0, 1],
        help="treat validation warnings as errors (0: False, 1: True)",
    )

    ARGS, unparsed = parser.parse_known_args()
    get_model_for_prod(ARGS)
    return


if __name__ == "__main__":
    main()
