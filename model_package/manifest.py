import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional


PACKAGE_FORMAT_VERSION = "1.0.0"
MANIFEST_FILENAME = "manifest.json"
REQUIRED_FILES = ["MLmodel", "model.pkl", "conda.yaml", "python_env.yaml", "requirements.txt"]
OPTIONAL_FILES = ["feature_stats.json"]


@dataclass
class ModelFileInfo:
    filename: str
    size_bytes: int
    sha256: str
    is_required: bool


@dataclass
class FeatureMetadata:
    name: str
    dtype: str
    nullable: bool
    description: Optional[str] = None


@dataclass
class ModelPackageManifest:
    package_format_version: str = PACKAGE_FORMAT_VERSION
    model_name: str = ""
    model_version: str = ""
    mlflow_run_id: str = ""
    created_at: str = ""
    description: str = ""
    files: List[ModelFileInfo] = field(default_factory=list)
    features: List[FeatureMetadata] = field(default_factory=list)
    feature_order: List[str] = field(default_factory=list)
    target_name: str = "Potability"
    metrics: Dict[str, float] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, package_dir: str) -> "ModelPackageManifest":
        manifest_path = os.path.join(package_dir, MANIFEST_FILENAME)
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        files = [ModelFileInfo(**f) for f in data.get("files", [])]
        features = [FeatureMetadata(**f) for f in data.get("features", [])]

        return cls(
            package_format_version=data.get("package_format_version", PACKAGE_FORMAT_VERSION),
            model_name=data.get("model_name", ""),
            model_version=data.get("model_version", ""),
            mlflow_run_id=data.get("mlflow_run_id", ""),
            created_at=data.get("created_at", ""),
            description=data.get("description", ""),
            files=files,
            features=features,
            feature_order=data.get("feature_order", []),
            target_name=data.get("target_name", "Potability"),
            metrics=data.get("metrics", {}),
            tags=data.get("tags", {}),
        )

    def save(self, package_dir: str) -> None:
        self.created_at = self.created_at or datetime.utcnow().isoformat() + "Z"
        manifest_path = os.path.join(package_dir, MANIFEST_FILENAME)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    def to_dict(self) -> dict:
        return asdict(self)
