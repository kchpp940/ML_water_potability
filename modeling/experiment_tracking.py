import os
import json
import time
from typing import Dict, Any, Optional, List

import mlflow

from training_results import TrainingResult


class ExperimentTracker:
    """
    独立的实验记录器，负责与 MLflow 交互。
    未来替换为其他追踪工具时，只需修改此类，不影响训练流程。
    """

    def __init__(self, experiment_name: str = "water_potability"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        self.experiment = mlflow.get_experiment_by_name(experiment_name)

    def log_run(self, result: TrainingResult) -> str:
        """
        将训练结果记录到 MLflow
        Returns:
            str: MLflow run ID
        """
        with mlflow.start_run(experiment_id=self.experiment.experiment_id) as run:
            mlflow.sklearn.log_model(result.best_estimator, result.model_config_key)
            mlflow.log_params(result.best_params)
            mlflow.log_param("imputer_type", result.imputer_type)
            mlflow.log_param("preprocessor_type", result.preprocessor_type)
            mlflow.log_param("transformer_type", result.transformer_type)
            mlflow.log_param("classifier_type", result.classifier_type)
            mlflow.log_param("is_pca", result.is_pca)
            mlflow.log_param("model_config_key", result.model_config_key)

            mlflow.log_metric("cv_f1_score", result.cv_best_f1)
            mlflow.log_metric("train_f1_score", result.train_f1)
            mlflow.log_metric("train_acc_score", result.train_acc)
            mlflow.log_metric("test_f1_score", result.test_f1)
            mlflow.log_metric("test_acc_score", result.test_acc)

            run_id = run.info.run_id
            return run_id


class SummaryGenerator:
    """
    摘要生成器，负责将训练结果转换为可比较的 JSON 报告。
    支持比较多个实验，输出排序后的结果。
    """

    def __init__(self, output_dir: str = "training_summaries"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_single_report(self, result: TrainingResult) -> Dict[str, Any]:
        """生成单个训练结果的 JSON 报告"""
        report = {
            "model_config": {
                "imputer_type": result.imputer_type,
                "preprocessor_type": result.preprocessor_type,
                "transformer_type": result.transformer_type,
                "classifier_type": result.classifier_type,
                "is_pca": result.is_pca,
                "model_config_key": result.model_config_key,
            },
            "best_hyperparameters": result.best_params,
            "metrics": {
                "cv_best_f1": result.cv_best_f1,
                "train_f1": result.train_f1,
                "train_acc": result.train_acc,
                "test_f1": result.test_f1,
                "test_acc": result.test_acc,
            },
            "dataset_info": result.dataset_info,
            "mlflow_run_id": result.mlflow_run_id,
            "timestamp": result.timestamp,
        }
        return report

    def generate_comparison_report(
        self,
        results: List[TrainingResult],
        sort_by: str = "test_f1",
        ascending: bool = False,
    ) -> Dict[str, Any]:
        """生成多个训练结果的比较报告，支持按指定指标排序"""
        reports = [self.generate_single_report(r) for r in results]

        sorted_reports = sorted(
            reports,
            key=lambda r: r["metrics"].get(sort_by, 0),
            reverse=not ascending,
        )

        best_idx = 0 if not ascending else -1
        best_config = sorted_reports[best_idx] if sorted_reports else None

        comparison = {
            "total_experiments": len(results),
            "sorted_by": sort_by,
            "ascending": ascending,
            "best_config": best_config,
            "all_experiments": sorted_reports,
        }
        return comparison

    def save_report(self, report: Dict[str, Any], filename: Optional[str] = None) -> str:
        """保存报告为 JSON 文件"""
        if filename is None:
            filename = f"training_summary_{int(time.time())}.json"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        return filepath

    def print_summary(self, result: TrainingResult) -> None:
        """在控制台打印训练摘要"""
        print("\n" + "=" * 60)
        print("TRAINING SUMMARY")
        print("=" * 60)
        print(f"Model Config: {result.model_config_key}")
        print(f"  Imputer:      {result.imputer_type}")
        print(f"  Preprocessor: {result.preprocessor_type}")
        print(f"  Transformer:  {result.transformer_type}")
        print(f"  Classifier:   {result.classifier_type}")
        print(f"  PCA:          {result.is_pca}")
        print("-" * 60)
        print("Metrics:")
        print(f"  CV Best F1:   {result.cv_best_f1:.6f}")
        print(f"  Train F1:     {result.train_f1:.6f}")
        print(f"  Train Acc:    {result.train_acc:.6f}")
        print(f"  Test F1:      {result.test_f1:.6f}")
        print(f"  Test Acc:     {result.test_acc:.6f}")
        print("-" * 60)
        if result.mlflow_run_id:
            print(f"MLflow Run ID: {result.mlflow_run_id}")
        print("=" * 60 + "\n")
