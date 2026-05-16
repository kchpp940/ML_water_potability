import os
import json
import hashlib
import yaml
from typing import List, Dict, Tuple, Optional


REQUIRED_FILES = [
    "MLmodel",
    "model.pkl",
    "conda.yaml",
    "python_env.yaml",
    "requirements.txt",
    "manifest.json",
    "feature_stats.json",
]

EXPECTED_FEATURE_ORDER = [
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

MANIFEST_REQUIRED_FIELDS = [
    "package_format_version",
    "model_name",
    "model_version",
    "files",
    "features",
    "feature_order",
    "target_name",
]

MLMODEL_REQUIRED_FIELDS = [
    "artifact_path",
    "flavors",
    "mlflow_version",
    "model_uuid",
    "run_id",
]

FEATURE_STATS_REQUIRED_FIELDS = [
    "feature_order",
    "num_features",
    "features",
]

FEATURE_REQUIRED_STATS = [
    "count",
    "mean",
    "std",
    "min",
    "max",
]


class ModelPackageValidationError(Exception):
    pass


class ModelPackageValidator:
    REQUIRED_FILES = REQUIRED_FILES
    EXPECTED_FEATURE_ORDER = EXPECTED_FEATURE_ORDER

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def _read_file(self, filename: str) -> Optional[str]:
        filepath = os.path.join(self.model_dir, filename)
        if not os.path.exists(filepath):
            return None
        with open(filepath, "r") as f:
            return f.read()

    def _read_json(self, filename: str) -> Optional[Dict]:
        content = self._read_file(filename)
        if content is None:
            return None
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            self.errors.append(f"Invalid JSON in {filename}: {str(e)}")
            return None

    def _read_yaml(self, filename: str) -> Optional[Dict]:
        content = self._read_file(filename)
        if content is None:
            return None
        try:
            return yaml.safe_load(content)
        except yaml.YAMLError as e:
            self.errors.append(f"Invalid YAML in {filename}: {str(e)}")
            return None

    def _compute_sha256(self, filepath: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _check_required_files_exist(self) -> None:
        for filename in self.REQUIRED_FILES:
            filepath = os.path.join(self.model_dir, filename)
            if not os.path.exists(filepath):
                self.errors.append(f"Required file missing: {filename}")

    def _check_manifest_integrity(self) -> None:
        manifest = self._read_json("manifest.json")
        if manifest is None:
            return

        for field in MANIFEST_REQUIRED_FIELDS:
            if field not in manifest:
                self.errors.append(f"Manifest missing required field: {field}")

        if "files" in manifest:
            for file_info in manifest["files"]:
                filename = file_info.get("filename")
                expected_sha256 = file_info.get("sha256")
                is_required = file_info.get("is_required", False)

                if not filename:
                    self.errors.append("Manifest file entry missing filename")
                    continue

                filepath = os.path.join(self.model_dir, filename)
                if not os.path.exists(filepath):
                    if is_required:
                        self.errors.append(f"Manifest lists required file but it's missing: {filename}")
                    else:
                        self.warnings.append(f"Manifest lists optional file but it's missing: {filename}")
                    continue

                if expected_sha256:
                    actual_sha256 = self._compute_sha256(filepath)
                    if actual_sha256 != expected_sha256:
                        self.errors.append(
                            f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {actual_sha256}"
                        )

    def _check_mlmodel_format(self) -> None:
        mlmodel = self._read_yaml("MLmodel")
        if mlmodel is None:
            return

        for field in MLMODEL_REQUIRED_FIELDS:
            if field not in mlmodel:
                self.errors.append(f"MLmodel missing required field: {field}")

        if "flavors" in mlmodel:
            if "sklearn" not in mlmodel["flavors"] and "python_function" not in mlmodel["flavors"]:
                self.errors.append("MLmodel must have either 'sklearn' or 'python_function' flavor")

            if "sklearn" in mlmodel["flavors"]:
                sklearn_flavor = mlmodel["flavors"]["sklearn"]
                if "pickled_model" not in sklearn_flavor:
                    self.errors.append("MLmodel sklearn flavor missing 'pickled_model' field")
                elif sklearn_flavor["pickled_model"] != "model.pkl":
                    self.errors.append(
                        f"MLmodel pickled_model should be 'model.pkl', got '{sklearn_flavor['pickled_model']}'"
                    )

            if "python_function" in mlmodel["flavors"]:
                pyfunc_flavor = mlmodel["flavors"]["python_function"]
                if "loader_module" not in pyfunc_flavor:
                    self.errors.append("MLmodel python_function flavor missing 'loader_module' field")

    def _check_dependency_files(self) -> None:
        conda_env = self._read_yaml("conda.yaml")
        requirements = self._read_file("requirements.txt")
        python_env = self._read_yaml("python_env.yaml")

        if conda_env is None or requirements is None:
            return

        conda_packages = set()
        if "dependencies" in conda_env:
            for dep in conda_env["dependencies"]:
                if isinstance(dep, str):
                    conda_packages.add(dep.split("=")[0].lower())
                elif isinstance(dep, dict) and "pip" in dep:
                    for pip_dep in dep["pip"]:
                        conda_packages.add(pip_dep.split("==")[0].lower())

        req_packages = set()
        for line in requirements.strip().split("\n"):
            if line and not line.startswith("#"):
                pkg_name = line.split("==")[0].strip().lower()
                if pkg_name:
                    req_packages.add(pkg_name)

        missing_in_conda = req_packages - conda_packages
        missing_in_requirements = conda_packages - req_packages

        for pkg in missing_in_conda:
            self.warnings.append(f"Package '{pkg}' in requirements.txt but not in conda.yaml")

        for pkg in missing_in_requirements:
            if pkg not in {"python", "pip"}:
                self.warnings.append(f"Package '{pkg}' in conda.yaml but not in requirements.txt")

        if python_env is not None:
            if "python" not in python_env:
                self.errors.append("python_env.yaml missing 'python' field")
            if "build_dependencies" not in python_env and "dependencies" not in python_env:
                self.warnings.append("python_env.yaml should have either 'build_dependencies' or 'dependencies'")

    def _check_feature_stats(self) -> None:
        feature_stats = self._read_json("feature_stats.json")
        if feature_stats is None:
            return

        for field in FEATURE_STATS_REQUIRED_FIELDS:
            if field not in feature_stats:
                self.errors.append(f"feature_stats.json missing required field: {field}")

        if "feature_order" in feature_stats:
            stats_feature_order = feature_stats["feature_order"]
            if stats_feature_order != EXPECTED_FEATURE_ORDER:
                self.errors.append(
                    f"Feature order mismatch in feature_stats.json. "
                    f"Expected: {EXPECTED_FEATURE_ORDER}, Got: {stats_feature_order}"
                )

        if "features" in feature_stats:
            for feature_name in EXPECTED_FEATURE_ORDER:
                if feature_name not in feature_stats["features"]:
                    self.errors.append(f"feature_stats.json missing stats for feature: {feature_name}")
                else:
                    feat_stats = feature_stats["features"][feature_name]
                    for field in FEATURE_REQUIRED_STATS:
                        if field not in feat_stats:
                            self.errors.append(
                                f"feature_stats.json missing '{field}' for feature: {feature_name}"
                            )

    def _check_feature_consistency(self) -> None:
        manifest = self._read_json("manifest.json")
        feature_stats = self._read_json("feature_stats.json")

        if manifest is None or feature_stats is None:
            return

        if "feature_order" in manifest and "feature_order" in feature_stats:
            if manifest["feature_order"] != feature_stats["feature_order"]:
                self.errors.append(
                    "Feature order mismatch between manifest.json and feature_stats.json. "
                    f"Manifest: {manifest['feature_order']}, Stats: {feature_stats['feature_order']}"
                )

        if "features" in manifest and "features" in feature_stats:
            manifest_features = {f["name"] for f in manifest["features"]}
            stats_features = set(feature_stats["features"].keys())

            missing_in_manifest = stats_features - manifest_features
            missing_in_stats = manifest_features - stats_features

            for feat in missing_in_manifest:
                self.errors.append(f"Feature '{feat}' in feature_stats.json but not in manifest.json")
            for feat in missing_in_stats:
                self.errors.append(f"Feature '{feat}' in manifest.json but not in feature_stats.json")

        if "feature_order" in manifest:
            if manifest["feature_order"] != EXPECTED_FEATURE_ORDER:
                self.errors.append(
                    f"Feature order in manifest does not match expected order. "
                    f"Expected: {EXPECTED_FEATURE_ORDER}, Got: {manifest['feature_order']}"
                )

    def validate(self, fail_on_warnings: bool = False) -> Tuple[bool, List[str], List[str]]:
        self.errors = []
        self.warnings = []

        self._check_required_files_exist()
        self._check_manifest_integrity()
        self._check_mlmodel_format()
        self._check_dependency_files()
        self._check_feature_stats()
        self._check_feature_consistency()

        is_valid = len(self.errors) == 0
        if fail_on_warnings:
            is_valid = is_valid and len(self.warnings) == 0

        return is_valid, self.errors, self.warnings

    def validate_or_raise(self, fail_on_warnings: bool = False) -> None:
        is_valid, errors, warnings = self.validate(fail_on_warnings)
        if not is_valid:
            error_msg = "Model package validation failed:\n"
            if errors:
                error_msg += "Errors:\n" + "\n".join(f"  - {e}" for e in errors) + "\n"
            if warnings and fail_on_warnings:
                error_msg += "Warnings (treated as errors):\n" + "\n".join(f"  - {w}" for w in warnings) + "\n"
            raise ModelPackageValidationError(error_msg)


def validate_model_package(model_dir: str, fail_on_warnings: bool = False) -> Tuple[bool, List[str], List[str]]:
    validator = ModelPackageValidator(model_dir)
    return validator.validate(fail_on_warnings)


def validate_model_package_or_raise(model_dir: str, fail_on_warnings: bool = False) -> None:
    validator = ModelPackageValidator(model_dir)
    validator.validate_or_raise(fail_on_warnings)
