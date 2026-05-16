import hashlib
import json
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd

from .manifest import (
    MANIFEST_FILENAME,
    OPTIONAL_FILES,
    REQUIRED_FILES,
    FeatureMetadata,
    ModelFileInfo,
    ModelPackageManifest,
)


def _sha256_file(filepath: str, chunk_size: int = 8192) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()


def _get_file_info(filepath: str, is_required: bool) -> ModelFileInfo:
    return ModelFileInfo(
        filename=os.path.basename(filepath),
        size_bytes=os.path.getsize(filepath),
        sha256=_sha256_file(filepath),
        is_required=is_required,
    )


def validate_package(package_dir: str) -> Tuple[bool, List[str]]:
    errors = []

    if not os.path.isdir(package_dir):
        errors.append(f"Package directory does not exist: {package_dir}")
        return False, errors

    manifest_path = os.path.join(package_dir, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        errors.append(
            f"Manifest file not found: {manifest_path}. "
            "validate_package() only works with standard packages. "
            "Legacy MLflow models without manifest cannot be validated."
        )
        return False, errors

    try:
        manifest = ModelPackageManifest.load(package_dir)
    except Exception as e:
        errors.append(f"Failed to load manifest: {e}")
        return False, errors

    for file_info in manifest.files:
        filepath = os.path.join(package_dir, file_info.filename)
        if not os.path.exists(filepath):
            if file_info.is_required:
                errors.append(f"Required file missing: {file_info.filename}")
            continue

        actual_sha256 = _sha256_file(filepath)
        if actual_sha256 != file_info.sha256:
            errors.append(
                f"Checksum mismatch for {file_info.filename}: "
                f"expected {file_info.sha256}, got {actual_sha256}"
            )

        actual_size = os.path.getsize(filepath)
        if actual_size != file_info.size_bytes:
            errors.append(
                f"Size mismatch for {file_info.filename}: "
                f"expected {file_info.size_bytes}, got {actual_size}"
            )

    missing_required = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(package_dir, f))]
    if missing_required:
        errors.append(f"Missing required MLflow model files: {missing_required}")

    return len(errors) == 0, errors


PACKAGE_TYPE_STANDARD = "standard"
PACKAGE_TYPE_LEGACY = "legacy"


def __check_mlflow_model_exists(package_dir: str) -> Tuple[bool, List[str]]:
    errors = []
    for filename in REQUIRED_FILES:
        filepath = os.path.join(package_dir, filename)
        if not os.path.exists(filepath):
            errors.append(f"Missing required MLflow model file: {filename}")
    return len(errors) == 0, errors


def __read_mlflow_run_id(package_dir: str) -> str:
    mlmodel_path = os.path.join(package_dir, "MLmodel")
    if not os.path.exists(mlmodel_path):
        return ""
    with open(mlmodel_path, "r") as f:
        for line in f:
            if line.startswith("run_id:"):
                return line.split(":", 1)[1].strip()
    return ""


def __get_legacy_info(package_dir: str) -> Dict:
    run_id = __read_mlflow_run_id(package_dir)
    return {
        "status": "ready",
        "package_type": PACKAGE_TYPE_LEGACY,
        "model_name": "unknown",
        "model_version": "unknown",
        "mlflow_run_id": run_id,
        "description": "Legacy MLflow model - missing manifest, file hashes, and feature metadata. "
        "Run get_model_for_production.py to export a standard package with full metadata.",
        "features": [],
        "target": "Potability",
        "metrics": {},
    }


class ModelPackage:
    def __init__(self, package_dir: str):
        self.package_dir = package_dir
        self.manifest: Optional[ModelPackageManifest] = None
        self._model = None
        self._package_type: str = PACKAGE_TYPE_STANDARD

    @property
    def package_type(self) -> str:
        return self._package_type

    @property
    def is_legacy(self) -> bool:
        return self._package_type == PACKAGE_TYPE_LEGACY

    @property
    def is_standard(self) -> bool:
        return self._package_type == PACKAGE_TYPE_STANDARD

    @classmethod
    def create(
        cls,
        source_model_dir: str,
        output_dir: str,
        model_name: str,
        model_version: str,
        mlflow_run_id: str = "",
        description: str = "",
        feature_stats: Optional[Dict] = None,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> "ModelPackage":
        os.makedirs(output_dir, exist_ok=True)

        source_abs = os.path.abspath(source_model_dir)
        output_abs = os.path.abspath(output_dir)
        same_dir = source_abs == output_abs

        for filename in REQUIRED_FILES:
            src = os.path.join(source_model_dir, filename)
            dst = os.path.join(output_dir, filename)
            if os.path.exists(src):
                if not same_dir:
                    shutil.copy2(src, dst)
            else:
                raise FileNotFoundError(f"Required file not found in source: {filename}")

        for filename in OPTIONAL_FILES:
            src = os.path.join(source_model_dir, filename)
            dst = os.path.join(output_dir, filename)
            if os.path.exists(src) and not same_dir:
                shutil.copy2(src, dst)

        if feature_stats is not None:
            stats_path = os.path.join(output_dir, "feature_stats.json")
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump(feature_stats, f, indent=2, ensure_ascii=False)

        package = cls(output_dir)

        files = []
        for filename in REQUIRED_FILES:
            filepath = os.path.join(output_dir, filename)
            files.append(_get_file_info(filepath, is_required=True))

        for filename in OPTIONAL_FILES:
            filepath = os.path.join(output_dir, filename)
            if os.path.exists(filepath):
                files.append(_get_file_info(filepath, is_required=False))

        feature_order = []
        features = []
        if feature_stats and "feature_order" in feature_stats:
            feature_order = feature_stats["feature_order"]
            for fname in feature_order:
                fstats = feature_stats["features"].get(fname, {})
                features.append(
                    FeatureMetadata(
                        name=fname,
                        dtype="float64",
                        nullable=fstats.get("nan_count", 0) > 0,
                        description=f"Feature with mean={fstats.get('mean', 'N/A'):.4f}",
                    )
                )

        mlmodel_path = os.path.join(output_dir, "MLmodel")
        run_id = mlflow_run_id
        if os.path.exists(mlmodel_path) and not run_id:
            with open(mlmodel_path, "r") as f:
                for line in f:
                    if line.startswith("run_id:"):
                        run_id = line.split(":", 1)[1].strip()
                        break

        package.manifest = ModelPackageManifest(
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=run_id,
            description=description,
            files=files,
            features=features,
            feature_order=feature_order,
            metrics=metrics or {},
            tags=tags or {},
        )

        package.manifest.save(output_dir)

        is_valid, errors = validate_package(output_dir)
        if not is_valid:
            raise ValueError(
                f"Generated package failed validation: {'; '.join(errors)}. "
                "This indicates a bug in the export process."
            )

        return package

    def load(self) -> None:
        is_valid, errors = validate_package(self.package_dir)
        if not is_valid:
            raise ValueError(f"Invalid standard model package: {'; '.join(errors)}")

        self.manifest = ModelPackageManifest.load(self.package_dir)
        self._model = mlflow.sklearn.load_model(self.package_dir)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            self.load()
        return self._model.predict(X)

    def get_info(self) -> Dict:
        if self._model is None:
            self.load()

        if self.manifest is None:
            raise RuntimeError("Manifest not loaded. Call load() first.")

        return {
            "status": "ready",
            "package_type": PACKAGE_TYPE_STANDARD,
            "model_name": self.manifest.model_name,
            "model_version": self.manifest.model_version,
            "created_at": self.manifest.created_at,
            "description": self.manifest.description,
            "features": self.manifest.feature_order,
            "target": self.manifest.target_name,
            "metrics": self.manifest.metrics,
        }


def load_package(package_dir: str) -> ModelPackage:
    manifest_path = os.path.join(package_dir, MANIFEST_FILENAME)
    has_manifest = os.path.exists(manifest_path)

    if has_manifest:
        package = ModelPackage(package_dir)
        package.load()
        return package
    else:
        is_valid, errors = __check_mlflow_model_exists(package_dir)
        if not is_valid:
            raise ValueError(f"Invalid MLflow model directory: {'; '.join(errors)}")

        package = ModelPackage(package_dir)
        package._model = mlflow.sklearn.load_model(package_dir)
        package._package_type = PACKAGE_TYPE_LEGACY

        original_get_info = package.get_info

        def legacy_get_info():
            return __get_legacy_info(package_dir)

        package.get_info = legacy_get_info
        return package
