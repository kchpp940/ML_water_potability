import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional

from sklearn.pipeline import Pipeline


@dataclass
class TrainingResult:
    """
    训练结果数据类，结构化存储单次模型训练的完整结果。
    这是一个纯数据结构，不依赖任何追踪或编排逻辑。
    """
    model_name: str
    imputer_type: str
    preprocessor_type: str
    transformer_type: str
    classifier_type: str
    is_pca: bool

    best_params: Dict[str, Any]
    cv_best_f1: float

    train_f1: float
    train_acc: float
    test_f1: float
    test_acc: float

    best_estimator: Pipeline
    dataset_info: Dict[str, int] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    mlflow_run_id: Optional[str] = None

    @property
    def model_config_key(self) -> str:
        """生成唯一的模型配置标识"""
        pca_str = "pca" if self.is_pca else "no_pca"
        return f"{self.imputer_type}_{self.preprocessor_type}_{self.transformer_type}_{pca_str}_{self.classifier_type}"

    def to_dict(self) -> Dict[str, Any]:
        """转换为可序列化的字典（排除不能序列化的 best_estimator）"""
        data = asdict(self)
        data.pop("best_estimator", None)
        return data
