import os
import sys
import tempfile
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

from preflight_config import preflight_config
from pipeline_components import ComponentRegistry


class PreflightCheckError(Exception):
    """Raised when preflight checks fail before training."""

    def __init__(self, failed_checks: List["CheckResult"]):
        self.failed_checks = failed_checks
        message = self._format_message()
        super().__init__(message)

    def _format_message(self) -> str:
        lines = [f"\n{'=' * 80}"]
        lines.append("PREFLIGHT CHECK FAILED")
        lines.append("=" * 80)
        lines.append("")
        for i, check in enumerate(self.failed_checks, 1):
            lines.append(f"[{i}] Check: {check.name}")
            lines.append(f"    Reason: {check.message}")
            if check.remediation:
                lines.append(f"    Fix:    {check.remediation}")
            lines.append("")
        lines.append("=" * 80)
        lines.append(
            f"Training aborted. {len(self.failed_checks)} check(s) must pass before GridSearch can start."
        )
        lines.append("=" * 80)
        return "\n".join(lines)


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str
    details: Dict = field(default_factory=dict)
    remediation: str = ""


@dataclass
class PreflightCheckReport:
    checks: List[CheckResult] = field(default_factory=list)
    failed: List[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult):
        self.checks.append(result)
        if not result.passed:
            self.failed.append(result)

    @property
    def all_passed(self) -> bool:
        return len(self.failed) == 0

    def print_report(self):
        print("\n" + "=" * 80)
        print("PREFLIGHT CHECK REPORT")
        print("=" * 80)
        for check in self.checks:
            status = "✓ PASS" if check.passed else "✗ FAIL"
            print(f"\n{status}: {check.name}")
            print(f"  {check.message}")
            if not check.passed and check.remediation:
                print(f"  → Fix: {check.remediation}")
            if check.details:
                for k, v in check.details.items():
                    print(f"    - {k}: {v}")
        print("\n" + "=" * 80)
        if self.all_passed:
            print("All preflight checks passed. Ready to start training.")
        else:
            print(f"FAILED: {len(self.failed)} check(s) failed.")
        print("=" * 80 + "\n")


EXPECTED_FEATURE_COLUMNS = preflight_config.feature_columns
TARGET_COLUMN = preflight_config.target_column


class PreflightChecker:
    def __init__(
        self,
        file_csv: str,
        imputer_type: str,
        preprocessor_type: str,
        transformer_type: str,
        classifier_type: str,
        is_pca: bool,
        max_missing_ratio: float = preflight_config.max_missing_ratio,
        mlflow_dir: str = preflight_config.mlflow_dir,
    ):
        self.file_csv = file_csv
        self.imputer_type = imputer_type
        self.preprocessor_type = preprocessor_type
        self.transformer_type = transformer_type
        self.classifier_type = classifier_type
        self.is_pca = is_pca
        self.max_missing_ratio = max_missing_ratio
        self.mlflow_dir = mlflow_dir
        self.report = PreflightCheckReport()
        self._df: Optional[pd.DataFrame] = None

    def run_all_checks(self) -> PreflightCheckReport:
        self._check_dataset_path()
        if self._df is not None:
            self._check_target_column()
            self._check_feature_columns_order()
            self._check_missing_values()
        self._check_mlflow_directory_writable()
        self._check_model_configuration()
        return self.report

    def _check_dataset_path(self):
        name = "Dataset Path"
        abs_path = os.path.abspath(self.file_csv)
        if not os.path.exists(self.file_csv):
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Dataset file not found at: {abs_path}",
                details={"provided_path": self.file_csv, "absolute_path": abs_path},
                remediation=(
                    "Check the --file_csv parameter. "
                    "Use an absolute path or ensure the relative path is correct "
                    "from your current working directory."
                )
            ))
            return
        if not os.path.isfile(self.file_csv):
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Path exists but is not a file: {abs_path}",
                details={"provided_path": self.file_csv, "absolute_path": abs_path},
                remediation=(
                    "The --file_csv path points to a directory or other non-file object. "
                    "Provide the full path to the CSV file (e.g., 'dataset/water_potability.csv')."
                )
            ))
            return
        try:
            self._df = pd.read_csv(self.file_csv)
            self.report.add(CheckResult(
                name=name,
                passed=True,
                message=f"Dataset loaded successfully from: {abs_path}",
                details={
                    "rows": len(self._df),
                    "columns": list(self._df.columns),
                    "file_size_mb": round(os.path.getsize(self.file_csv) / 1024 / 1024, 2)
                }
            ))
        except pd.errors.EmptyDataError:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message="CSV file is empty or contains no data rows.",
                details={"error_type": "EmptyDataError"},
                remediation=(
                    "The CSV file is empty. Provide a valid dataset file "
                    "with at least a header row and data rows."
                )
            ))
        except pd.errors.ParserError as e:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"CSV file is malformed and cannot be parsed: {str(e)}",
                details={"error_type": "ParserError"},
                remediation=(
                    "Check the CSV file for formatting issues: inconsistent column counts, "
                    "unclosed quotes, or invalid escape characters. Open the file in a text editor "
                    "or run 'head -20 dataset/water_potability.csv' to inspect."
                )
            ))
        except UnicodeDecodeError:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message="CSV file encoding is not UTF-8 compatible.",
                details={"error_type": "UnicodeDecodeError"},
                remediation=(
                    "Convert the CSV file to UTF-8 encoding or check for non-standard characters. "
                    "Use 'file -I dataset/water_potability.csv' to check the current encoding."
                )
            ))
        except Exception as e:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Failed to read CSV file: {type(e).__name__}: {str(e)}",
                details={"error_type": type(e).__name__},
                remediation=(
                    "Check the CSV file is not corrupted and has proper read permissions. "
                    "Run 'ls -l dataset/water_potability.csv' to verify file permissions."
                )
            ))

    def _check_target_column(self):
        name = "Target Column"
        if TARGET_COLUMN not in self._df.columns:
            available = ", ".join(f"'{c}'" for c in self._df.columns)
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Target column '{TARGET_COLUMN}' not found in dataset.",
                details={
                    "expected_target": TARGET_COLUMN,
                    "available_columns": list(self._df.columns)
                },
                remediation=(
                    f"The dataset must contain a column named '{TARGET_COLUMN}' as the label. "
                    f"Available columns: [{available}]. "
                    f"Check the CSV header row or set target_column in modeling/preflight_config.py."
                )
            ))
            return
        target_series = self._df[TARGET_COLUMN]
        unique_vals = sorted(target_series.dropna().unique())
        if target_series.isna().sum() > 0:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Target column '{TARGET_COLUMN}' contains {target_series.isna().sum()} null value(s).",
                details={
                    "dtype": str(target_series.dtype),
                    "null_count": int(target_series.isna().sum())
                },
                remediation=(
                    f"Remove or impute rows with null values in the '{TARGET_COLUMN}' column "
                    f"before training. Use df.dropna(subset=['{TARGET_COLUMN}']) or fill missing labels."
                )
            ))
            return
        self.report.add(CheckResult(
            name=name,
            passed=True,
            message=f"Target column '{TARGET_COLUMN}' is present and valid",
            details={
                "dtype": str(target_series.dtype),
                "unique_values": unique_vals,
                "null_count": int(target_series.isna().sum())
            }
        ))

    def _check_feature_columns_order(self):
        name = "Feature Columns Order"
        actual_cols = [c for c in self._df.columns if c != TARGET_COLUMN]
        expected_cols = EXPECTED_FEATURE_COLUMNS
        if actual_cols == expected_cols:
            self.report.add(CheckResult(
                name=name,
                passed=True,
                message="Feature columns are in the expected order",
                details={"columns": actual_cols}
            ))
            return
        missing = [c for c in expected_cols if c not in actual_cols]
        extra = [c for c in actual_cols if c not in expected_cols]
        reordered = actual_cols != expected_cols and not missing and not extra
        details = {}
        remediation_parts = []
        if missing:
            details["missing_columns"] = missing
            remediation_parts.append(
                f"add missing column(s): {', '.join(missing)}"
            )
        if extra:
            details["unexpected_columns"] = extra
            remediation_parts.append(
                f"remove unexpected column(s): {', '.join(extra)}"
            )
        if reordered:
            details["expected_order"] = expected_cols
            details["actual_order"] = actual_cols
            remediation_parts.append(
                f"reorder columns to match: [{', '.join(expected_cols)}]"
            )
        messages = []
        if missing:
            messages.append(f"Missing {len(missing)} expected column(s)")
        if extra:
            messages.append(f"Found {len(extra)} unexpected column(s)")
        if reordered:
            messages.append("Columns are in wrong order")
        self.report.add(CheckResult(
            name=name,
            passed=False,
            message="; ".join(messages),
            details=details,
            remediation=(
                f"Adjust the CSV columns: {'; '.join(remediation_parts)}. "
                f"Expected feature columns (in order): [{', '.join(expected_cols)}]. "
                f"Update modeling/preflight_config.py if the schema has changed."
            )
        ))

    def _check_missing_values(self):
        name = "Missing Values Ratio"
        total_rows = len(self._df)
        missing_per_col = self._df.isna().sum()
        ratio_per_col = missing_per_col / total_rows
        high_missing = ratio_per_col[ratio_per_col > self.max_missing_ratio]
        if not high_missing.empty:
            missing_details = {
                col: f"{ratio:.1%} ({count}/{total_rows})"
                for col, ratio, count in zip(
                    high_missing.index, high_missing.values,
                    missing_per_col[high_missing.index]
                )
            }
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=(
                    f"{len(high_missing)} column(s) exceed max missing ratio of "
                    f"{self.max_missing_ratio:.0%}"
                ),
                details=missing_details,
                remediation=(
                    f"Columns with >{self.max_missing_ratio:.0%} missing values: "
                    f"{', '.join(high_missing.index)}. "
                    f"Either impute/drop these columns before training, or increase "
                    f"max_missing_ratio in modeling/preflight_config.py."
                )
            ))
            return
        total_missing = missing_per_col.sum()
        overall_ratio = total_missing / (total_rows * len(self._df.columns))
        self.report.add(CheckResult(
            name=name,
            passed=True,
            message=f"All columns within acceptable missing ratio (<= {self.max_missing_ratio:.0%})",
            details={
                "total_missing_cells": int(total_missing),
                "overall_missing_ratio": f"{overall_ratio:.2%}",
                "per_column_missing": {
                    col: f"{ratio_per_col[col]:.1%} ({missing_per_col[col]})"
                    for col in self._df.columns if missing_per_col[col] > 0
                }
            }
        ))

    def _check_mlflow_directory_writable(self):
        name = "MLflow Directory Writable"
        mlflow_dir = self.mlflow_dir
        abs_mlflow_dir = os.path.abspath(mlflow_dir)
        try:
            os.makedirs(mlflow_dir, exist_ok=True)
            test_file = tempfile.NamedTemporaryFile(
                mode="w", dir=mlflow_dir, suffix=".tmp", delete=False
            )
            test_file.write("preflight_write_test")
            test_file.close()
            os.unlink(test_file.name)
            self.report.add(CheckResult(
                name=name,
                passed=True,
                message=f"MLflow directory is writable: {abs_mlflow_dir}",
                details={"mlflow_dir": abs_mlflow_dir}
            ))
        except PermissionError:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Permission denied: cannot write to MLflow directory '{abs_mlflow_dir}'",
                details={"mlflow_dir": abs_mlflow_dir, "error_type": "PermissionError"},
                remediation=(
                    f"Change directory permissions with 'chmod u+w {abs_mlflow_dir}' "
                    f"or set mlflow_dir in modeling/preflight_config.py to a writable path."
                )
            ))
        except OSError as e:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Cannot write to MLflow directory: {str(e)}",
                details={
                    "mlflow_dir": abs_mlflow_dir,
                    "error_type": type(e).__name__
                },
                remediation=(
                    f"The MLflow directory path is invalid or the filesystem is read-only. "
                    f"Set mlflow_dir in modeling/preflight_config.py to a valid writable path, "
                    f"e.g., './mlruns'."
                )
            ))
        except Exception as e:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message=f"Cannot write to MLflow directory: {type(e).__name__}: {str(e)}",
                details={
                    "mlflow_dir": abs_mlflow_dir,
                    "error_type": type(e).__name__
                },
                remediation=(
                    f"Check the mlflow_dir setting in modeling/preflight_config.py. "
                    f"Ensure the directory exists and is writable."
                )
            ))

    def _check_model_configuration(self):
        name = "Model Configuration"
        errors = []
        warnings = []
        remediation_steps = []
        if self.imputer_type not in ComponentRegistry.IMPUTERS:
            valid = list(ComponentRegistry.IMPUTERS.keys())
            errors.append(
                f"Invalid imputer_type '{self.imputer_type}'. Valid options: {valid}"
            )
            remediation_steps.append(
                f"Set --imputer_type to one of: {', '.join(valid)}"
            )
        if self.preprocessor_type != "none" and self.preprocessor_type not in ComponentRegistry.PREPROCESSORS:
            valid = ["none"] + list(ComponentRegistry.PREPROCESSORS.keys())
            errors.append(
                f"Invalid preprocessor_type '{self.preprocessor_type}'. Valid options: {valid}"
            )
            remediation_steps.append(
                f"Set --preprocessor_type to one of: {', '.join(valid)}"
            )
        if self.transformer_type != "none" and self.transformer_type not in ComponentRegistry.TRANSFORMERS:
            valid = ["none"] + list(ComponentRegistry.TRANSFORMERS.keys())
            errors.append(
                f"Invalid transformer_type '{self.transformer_type}'. Valid options: {valid}"
            )
            remediation_steps.append(
                f"Set --transformer_type to one of: {', '.join(valid)}"
            )
        if self.classifier_type not in ComponentRegistry.CLASSIFIERS:
            valid = list(ComponentRegistry.CLASSIFIERS.keys())
            errors.append(
                f"Invalid classifier_type '{self.classifier_type}'. Valid options: {valid}"
            )
            remediation_steps.append(
                f"Set --classifier_type to one of: {', '.join(valid)}"
            )
        if self.transformer_type != "none" and self.preprocessor_type == "none":
            transformer_config = ComponentRegistry.TRANSFORMERS.get(self.transformer_type, {})
            recommended = transformer_config.get("recommended_preprocessor", "std")
            warnings.append(
                f"Transformer '{self.transformer_type}' requires preprocessor. "
                f"Will auto-select '{recommended}' scaler."
            )
        if self.is_pca and self.preprocessor_type == "none" and self.transformer_type == "none":
            warnings.append("PCA requires preprocessing. Will need to set a preprocessor.")
        details = {"configuration": {
            "imputer_type": self.imputer_type,
            "preprocessor_type": self.preprocessor_type,
            "transformer_type": self.transformer_type,
            "classifier_type": self.classifier_type,
            "is_pca": self.is_pca
        }}
        if warnings:
            details["warnings"] = warnings
        if errors:
            self.report.add(CheckResult(
                name=name,
                passed=False,
                message="Invalid model configuration: " + "; ".join(errors),
                details=details,
                remediation="Fix the following parameter(s): " + "; ".join(remediation_steps)
            ))
        else:
            msg = "Model configuration is valid"
            if warnings:
                msg += f" ({len(warnings)} warning(s))"
            self.report.add(CheckResult(
                name=name,
                passed=True,
                message=msg,
                details=details
            ))


def run_preflight_checks(
    file_csv: str,
    imputer_type: str,
    preprocessor_type: str,
    transformer_type: str,
    classifier_type: str,
    is_pca: bool,
    raise_on_failure: bool = True,
) -> PreflightCheckReport:
    """Run all preflight checks and return the report.

    This function only handles the checking logic. It does NOT call sys.exit().
    Callers are responsible for catching PreflightCheckError and deciding
    whether to abort the process.

    Args:
        file_csv: Path to the dataset CSV file.
        imputer_type: Imputer type to validate.
        preprocessor_type: Preprocessor type to validate.
        transformer_type: Transformer type to validate.
        classifier_type: Classifier type to validate.
        is_pca: Whether PCA is enabled.
        raise_on_failure: If True, raise PreflightCheckError when checks fail.
            If False, return the report even on failure (for inspection).

    Returns:
        PreflightCheckReport containing all check results.

    Raises:
        PreflightCheckError: If raise_on_failure is True and any check fails.
    """
    checker = PreflightChecker(
        file_csv=file_csv,
        imputer_type=imputer_type,
        preprocessor_type=preprocessor_type,
        transformer_type=transformer_type,
        classifier_type=classifier_type,
        is_pca=is_pca,
    )
    report = checker.run_all_checks()
    report.print_report()
    if not report.all_passed and raise_on_failure:
        raise PreflightCheckError(report.failed)
    return report
