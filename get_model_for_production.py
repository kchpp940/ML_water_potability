import os
import yaml
import shutil
import argparse
import hashlib
from pathlib import Path


def compute_file_hash(file_path, algorithm="md5"):
    hash_obj = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def validate_version_dir(version_dir_path):
    meta_yaml_path = os.path.join(version_dir_path, "meta.yaml")
    if not os.path.isfile(meta_yaml_path):
        return None
    try:
        with open(meta_yaml_path, "r") as f:
            metadata = yaml.safe_load(f)
    except Exception:
        return None
    if not isinstance(metadata, dict):
        return None
    storage_location = metadata.get("storage_location")
    if not storage_location:
        return None
    source_dir = storage_location.replace("file://", "")
    if not os.path.isdir(source_dir):
        return None
    version = metadata.get("version")
    return {"version": version, "source_dir": source_dir, "metadata": metadata}


def get_latest_registered_model(dir_reg_models, model_name):
    if not os.path.isdir(dir_reg_models):
        raise FileNotFoundError(
            f"MLflow model registry directory not found: {dir_reg_models}. "
            f"No registered models for '{model_name}'."
        )
    version_dirs = []
    for entry in os.listdir(dir_reg_models):
        entry_path = os.path.join(dir_reg_models, entry)
        if os.path.isdir(entry_path):
            version_info = validate_version_dir(entry_path)
            if version_info is not None:
                version_info["version_dir"] = entry
                version_dirs.append(version_info)
    if not version_dirs:
        raise FileNotFoundError(
            f"No valid registered model versions found in: {dir_reg_models}. "
            f"Ensure models are properly registered with MLflow."
        )
    def version_key(v):
        ver = v.get("version")
        try:
            return int(ver)
        except (TypeError, ValueError):
            return 0
    version_dirs.sort(key=version_key, reverse=True)
    return version_dirs[0]


def clean_target_directory(target_dir):
    if not os.path.isdir(target_dir):
        return
    for entry in os.listdir(target_dir):
        entry_path = os.path.join(target_dir, entry)
        try:
            if os.path.isdir(entry_path):
                shutil.rmtree(entry_path)
            else:
                os.remove(entry_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to clean existing file/directory: {entry_path}. Error: {e}"
            )


def copy_directory_with_validation(source_dir, target_dir):
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source model directory not found: {source_dir}")
    os.makedirs(target_dir, exist_ok=True)
    copied_items = []
    for entry in os.listdir(source_dir):
        src_path = os.path.join(source_dir, entry)
        dst_path = os.path.join(target_dir, entry)
        try:
            if os.path.isdir(src_path):
                shutil.copytree(src_path, dst_path)
            else:
                shutil.copy2(src_path, dst_path)
            copied_items.append(entry)
        except Exception as e:
            raise RuntimeError(
                f"Failed to copy {src_path} to {dst_path}. Error: {e}"
            )
    verify_copy(source_dir, target_dir)
    return copied_items


def verify_copy(source_dir, target_dir):
    source_items = set(os.listdir(source_dir))
    target_items = set(os.listdir(target_dir))
    missing_in_target = source_items - target_items
    extra_in_target = target_items - source_items
    if missing_in_target:
        raise RuntimeError(
            f"Copy verification failed: files missing in target: {sorted(missing_in_target)}"
        )
    if extra_in_target:
        raise RuntimeError(
            f"Copy verification failed: unexpected files in target: {sorted(extra_in_target)}"
        )
    for item in source_items:
        src_path = os.path.join(source_dir, item)
        dst_path = os.path.join(target_dir, item)
        if os.path.isfile(src_path):
            src_hash = compute_file_hash(src_path)
            dst_hash = compute_file_hash(dst_path)
            if src_hash != dst_hash:
                raise RuntimeError(
                    f"Copy verification failed: file content mismatch for {item}"
                )
        elif os.path.isdir(src_path):
            verify_copy(src_path, dst_path)


def get_model_for_prod(ARGS):
    dir_reg_models = os.path.join(ARGS.dir_mlflow_logs, "models", ARGS.model_name)
    print(f"MLflow model registry path: {dir_reg_models}")
    print(f"Model name: {ARGS.model_name}")
    print("=" * 60)
    print("Step 1: Discovering registered model versions...")
    latest_model = get_latest_registered_model(dir_reg_models, ARGS.model_name)
    version = latest_model["version"]
    source_dir = latest_model["source_dir"]
    version_dir = latest_model["version_dir"]
    print(f"  ✓ Found version directory: {version_dir}")
    print(f"  ✓ Metadata version: {version}")
    print(f"  ✓ Source model location: {source_dir}")
    print("=" * 60)
    print("Step 2: Preparing target directory...")
    target_dir = ARGS.dir_model_for_prod
    print(f"  Target directory: {target_dir}")
    if os.path.isdir(target_dir):
        print(f"  Cleaning existing contents in target directory...")
        clean_target_directory(target_dir)
        print(f"  ✓ Target directory cleaned")
    else:
        print(f"  Creating target directory...")
        os.makedirs(target_dir, exist_ok=True)
        print(f"  ✓ Target directory created")
    print("=" * 60)
    print("Step 3: Copying model files...")
    copied_items = copy_directory_with_validation(source_dir, target_dir)
    print(f"  ✓ Copied {len(copied_items)} items:")
    for item in sorted(copied_items):
        print(f"    - {item}")
    print("=" * 60)
    print("Step 4: Verifying copy integrity...")
    print("  ✓ All files present in target directory")
    print("  ✓ File contents verified (hash match)")
    print("=" * 60)
    print("SUCCESS: Model export completed!")
    print(f"  Model version: {version}")
    print(f"  Exported to: {os.path.abspath(target_dir)}")


def main():
    model_name = "water_potability"
    dir_mlflow_logs = "mlruns"
    dir_model_for_prod = "model_for_production"
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Export the latest registered MLflow model for production use."
    )
    parser.add_argument(
        "--model_name",
        default=model_name,
        type=str,
        help="Name of the registered model in MLflow",
    )
    parser.add_argument(
        "--dir_mlflow_logs",
        default=dir_mlflow_logs,
        type=str,
        help="Path to the MLflow tracking logs directory (mlruns)",
    )
    parser.add_argument(
        "--dir_model_for_prod",
        default=dir_model_for_prod,
        type=str,
        help="Target directory for the production model",
    )
    ARGS, unparsed = parser.parse_known_args()
    try:
        get_model_for_prod(ARGS)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        raise SystemExit(1)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        raise SystemExit(1)
    except Exception as e:
        print(f"\nUNEXPECTED ERROR: {type(e).__name__}: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
