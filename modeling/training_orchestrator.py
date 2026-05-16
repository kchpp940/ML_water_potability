import time
from typing import Dict, Any, Optional, List

from training_results import TrainingResult
from experiment_tracking import (
    ExperimentTracker,
    SummaryGenerator,
)


class TrainingOrchestrator:
    """
    训练协调器，应用层编排组件。
    负责编排训练流程中的各个组件：训练函数只负责产出结果，
    记录和报告由协调器统一调用。
    支持单次训练和批量实验，后续扩展新的追踪方式或报告格式只需新增组件。
    """

    def __init__(
        self,
        train_fn,
        experiment_name: str = "water_potability",
        summary_output_dir: str = "training_summaries",
    ):
        """
        Args:
            train_fn: 训练函数，接收任意参数并返回 TrainingResult
            experiment_name: MLflow 实验名称
            summary_output_dir: 摘要报告输出目录
        """
        self._train_fn = train_fn
        self._tracker = ExperimentTracker(experiment_name=experiment_name)
        self._summary_gen = SummaryGenerator(output_dir=summary_output_dir)
        self._results: List[TrainingResult] = []

    @property
    def results(self) -> List[TrainingResult]:
        """获取所有历史训练结果"""
        return list(self._results)

    def run_single(
        self,
        *args,
        log_to_mlflow: bool = True,
        save_summary: bool = True,
        print_summary: bool = True,
        **kwargs,
    ) -> TrainingResult:
        """
        执行单次训练并处理后续流程。

        Args:
            *args: 传递给训练函数的位置参数
            log_to_mlflow: 是否记录到 MLflow
            save_summary: 是否保存 JSON 报告
            print_summary: 是否在控制台打印摘要
            **kwargs: 传递给训练函数的关键字参数

        Returns:
            TrainingResult: 结构化的训练结果
        """
        result = self._train_fn(*args, **kwargs)
        self._results.append(result)

        if log_to_mlflow:
            result.mlflow_run_id = self._tracker.log_run(result)

        if print_summary:
            self._summary_gen.print_summary(result)

        if save_summary:
            report = self._summary_gen.generate_single_report(result)
            filepath = self._summary_gen.save_report(report)
            print(f"Training report saved to: {filepath}")

        return result

    def run_batch(
        self,
        configs: List[Dict[str, Any]],
        log_to_mlflow: bool = True,
        save_summary: bool = True,
        print_summary: bool = True,
        comparison_sort_by: str = "test_f1",
        comparison_filename: Optional[str] = None,
    ) -> List[TrainingResult]:
        """
        批量执行多个训练配置，自动生成比较报告。

        Args:
            configs: 训练配置列表，每项是传递给 train_fn 的 kwargs 字典
            log_to_mlflow: 是否记录到 MLflow
            save_summary: 是否保存每个训练的 JSON 报告
            print_summary: 是否在控制台打印每个训练的摘要
            comparison_sort_by: 比较报告的排序指标
            comparison_filename: 比较报告文件名，默认自动生成

        Returns:
            List[TrainingResult]: 所有训练结果的列表
        """
        print(f"\n{'=' * 60}")
        print(f"BATCH EXPERIMENT: {len(configs)} configs")
        print(f"{'=' * 60}")

        for idx, config in enumerate(configs):
            print(f"\n--- Experiment {idx + 1}/{len(configs)} ---")
            self.run_single(
                **config,
                log_to_mlflow=log_to_mlflow,
                save_summary=save_summary,
                print_summary=print_summary,
            )

        if len(self._results) > 1:
            comparison = self._summary_gen.generate_comparison_report(
                self._results,
                sort_by=comparison_sort_by,
                ascending=False,
            )
            filepath = self._summary_gen.save_report(
                comparison,
                filename=comparison_filename or f"batch_comparison_{int(time.time())}.json",
            )
            print(f"\nBatch comparison report saved to: {filepath}")
            print(f"Best config (by {comparison_sort_by}): {comparison['best_config']['model_config']['model_config_key']}")

        return self.results
