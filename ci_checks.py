#!/usr/bin/env python3
import argparse
import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.resolve()

CHECK_NAMES = {
    "syntax": "Python Syntax Check",
    "model": "Model Directory Check",
    "sample": "Prediction Sample Check",
    "readme": "README Consistency Check",
}


class CICheckResult:
    def __init__(self, name: str, passed: bool, message: str = ""):
        self.name = name
        self.passed = passed
        self.message = message

    def __str__(self):
        status = "PASS" if self.passed else "FAIL"
        msg = f" - {self.message}" if self.message else ""
        return f"[{status}] {self.name}{msg}"


class CIChecker:
    def __init__(self, only_check: str | None = None, deep_import: bool = False):
        self.results: list[CICheckResult] = []
        self.only_check = only_check
        self.deep_import = deep_import

    def add_result(self, name: str, passed: bool, message: str = ""):
        self.results.append(CICheckResult(name, passed, message))

    def _should_run(self, check_key: str) -> bool:
        if self.only_check is None:
            return True
        return self.only_check == check_key

    def run_all(self) -> bool:
        print("=" * 70)
        if self.deep_import:
            print("CI Quality Check - Deep Script Import Check")
        elif self.only_check:
            print(f"CI Quality Check - {CHECK_NAMES[self.only_check]}")
        else:
            print("CI Quality Checks - Water Potability ML Project")
        print("=" * 70)
        print()

        if self.deep_import:
            self.check_script_imports()
        else:
            if self._should_run("syntax"):
                self.check_python_syntax()
            self.check_script_imports()
            if self._should_run("model"):
                self.check_model_directory_structure()
            if self._should_run("sample"):
                self.check_prediction_sample_construction()
            if self._should_run("readme"):
                self.check_readme_command_consistency()

        return self.print_summary()

    def check_python_syntax(self):
        if self.only_check:
            print("[Check] Python Syntax Validation")
        else:
            print("[Check 1/5] Python Syntax Validation")
        print("-" * 70)

        py_files = list(PROJECT_ROOT.rglob("*.py"))
        exclude_dirs = ["__pycache__", ".venv", "venv", "docs/_build"]
        py_files = [
            f for f in py_files
            if not any(excl in str(f) for excl in exclude_dirs)
        ]

        errors = []
        for py_file in py_files:
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    source = f.read()
                ast.parse(source, filename=str(py_file))
            except SyntaxError as e:
                errors.append(f"  {py_file.relative_to(PROJECT_ROOT)}: Line {e.lineno}: {e.msg}")

        if errors:
            self.add_result(
                "Python Syntax Check",
                False,
                f"Found {len(errors)} syntax error(s):\n" + "\n".join(errors)
            )
        else:
            self.add_result(
                "Python Syntax Check",
                True,
                f"All {len(py_files)} Python files have valid syntax"
            )
        print(self.results[-1])
        print()

    def _check_script_import_in_subprocess(self, module_name: str, project_root: str) -> tuple[bool, str]:
        script = f"""
import sys
import importlib
import traceback

sys.path.insert(0, {project_root!r})
try:
    importlib.import_module({module_name!r})
    print("IMPORT_OK")
    sys.exit(0)
except Exception as e:
    print(f"IMPORT_ERROR: {{type(e).__name__}}: {{e}}")
    sys.exit(1)
"""
        try:
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = result.stdout.strip()
            if result.returncode == 0 and "IMPORT_OK" in output:
                return True, ""
            for line in output.split("\n"):
                if line.startswith("IMPORT_ERROR:"):
                    return False, line[len("IMPORT_ERROR:"):].strip()
            return False, result.stderr.strip() or "Unknown import error"
        except subprocess.TimeoutExpired:
            return False, "Import check timed out after 30s"
        except Exception as e:
            return False, f"Subprocess error: {type(e).__name__}: {e}"

    def _check_script_syntax_only(self, script_path: Path) -> tuple[bool, str]:
        try:
            with open(script_path, "r", encoding="utf-8") as f:
                source = f.read()
            ast.parse(source, filename=str(script_path))

            tree = ast.parse(source)
            has_main = False
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    if isinstance(node.test, ast.Compare):
                        if (isinstance(node.test.left, ast.Name) and
                            node.test.left.id == "__name__"):
                            has_main = True
                            break

            return True, ""
        except SyntaxError as e:
            return False, f"Syntax error: Line {e.lineno}: {e.msg}"
        except Exception as e:
            return False, f"Parse error: {type(e).__name__}: {e}"

    def check_script_imports(self):
        if self.deep_import:
            print("[Check] Key Script Import Validation (Deep Mode)")
        else:
            print("[Check 2/5] Key Script Import Validation (Light Mode)")
        print("-" * 70)

        key_scripts = [
            ("config", PROJECT_ROOT / "config.py"),
            ("app", PROJECT_ROOT / "app.py"),
            ("get_model_for_production", PROJECT_ROOT / "get_model_for_production.py"),
            ("test_post_request", PROJECT_ROOT / "test_post_request.py"),
            ("modeling.data_utils", PROJECT_ROOT / "modeling" / "data_utils.py"),
            ("modeling.ml_model_dev", PROJECT_ROOT / "modeling" / "ml_model_dev.py"),
            ("modeling.ml_model_test", PROJECT_ROOT / "modeling" / "ml_model_test.py"),
        ]

        errors = []

        if self.deep_import:
            for module_name, script_path in key_scripts:
                if not script_path.exists():
                    errors.append(f"  {script_path.relative_to(PROJECT_ROOT)}: File not found")
                    continue

                success, error_msg = self._check_script_import_in_subprocess(
                    module_name, str(PROJECT_ROOT)
                )
                if not success:
                    errors.append(f"  {script_path.relative_to(PROJECT_ROOT)}: {error_msg}")

            if errors:
                self.add_result(
                    "Script Import Check",
                    False,
                    f"Found {len(errors)} import error(s):\n" + "\n".join(errors)
                )
            else:
                self.add_result(
                    "Script Import Check",
                    True,
                    f"All {len(key_scripts)} key scripts imported successfully"
                )
        else:
            for module_name, script_path in key_scripts:
                if not script_path.exists():
                    errors.append(f"  {script_path.relative_to(PROJECT_ROOT)}: File not found")
                    continue

                success, error_msg = self._check_script_syntax_only(script_path)
                if not success:
                    errors.append(f"  {script_path.relative_to(PROJECT_ROOT)}: {error_msg}")

            if errors:
                self.add_result(
                    "Script Import Check",
                    False,
                    f"Found {len(errors)} issue(s):\n" + "\n".join(errors)
                )
            else:
                self.add_result(
                    "Script Import Check",
                    True,
                    f"All {len(key_scripts)} key scripts exist and have valid syntax (use --deep-import for deep import check)"
                )

        print(self.results[-1])
        print()

    def check_model_directory_structure(self):
        if self.only_check:
            print("[Check] Model Directory Structure Validation")
        else:
            print("[Check 3/5] Model Directory Structure Validation")
        print("-" * 70)

        model_dir = PROJECT_ROOT / "model_for_production"
        required_files = [
            "MLmodel",
            "model.pkl",
            "conda.yaml",
            "python_env.yaml",
            "requirements.txt",
        ]

        errors = []
        if not model_dir.exists():
            errors.append(f"  Directory not found: {model_dir}")
        else:
            for req_file in required_files:
                file_path = model_dir / req_file
                if not file_path.exists():
                    errors.append(f"  Missing required file: {req_file}")

        if errors:
            self.add_result(
                "Model Directory Check",
                False,
                f"Found {len(errors)} issue(s):\n" + "\n".join(errors)
            )
        else:
            self.add_result(
                "Model Directory Check",
                True,
                f"Model directory structure is valid with all {len(required_files)} required files"
            )
        print(self.results[-1])
        print()

    def check_prediction_sample_construction(self):
        if self.only_check:
            print("[Check] Prediction Sample Construction Validation")
        else:
            print("[Check 4/5] Prediction Sample Construction Validation")
        print("-" * 70)

        errors = []

        try:
            import numpy as np

            from modeling.data_utils import WaterPotabilityDataLoader

            csv_path = PROJECT_ROOT / "dataset" / "water_potability.csv"
            if not csv_path.exists():
                errors.append(f"  Dataset file not found: {csv_path}")
            else:
                data_loader = WaterPotabilityDataLoader(str(csv_path))
                data_loader.read_csv_file()
                data_loader.split_data()

                list_cols = data_loader.df_csv.columns[:-1].tolist()
                expected_cols = [
                    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
                    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
                ]

                if list_cols != expected_cols:
                    errors.append(
                        f"  Column mismatch. Expected: {expected_cols}, Got: {list_cols}"
                    )

                X_test, _ = data_loader.get_data_from_data_frame(which_set="test")

                sample_idx = 0
                list_values = list(X_test[sample_idx, :])
                encoded_data = dict(zip(list_cols, list_values))

                if len(encoded_data) != 9:
                    errors.append(
                        f"  Sample should have 9 features, got {len(encoded_data)}"
                    )

                if X_test.shape[1] != 9:
                    errors.append(
                        f"  Feature array should have 9 columns, got {X_test.shape[1]}"
                    )

        except Exception as e:
            errors.append(f"  {type(e).__name__}: {e}")

        if errors:
            self.add_result(
                "Prediction Sample Check",
                False,
                f"Found {len(errors)} issue(s):\n" + "\n".join(errors)
            )
        else:
            self.add_result(
                "Prediction Sample Check",
                True,
                "Prediction sample construction works correctly with 9 features"
            )
        print(self.results[-1])
        print()

    def check_readme_command_consistency(self):
        if self.only_check:
            print("[Check] README Command Consistency Validation")
        else:
            print("[Check 5/5] README Command Consistency Validation")
        print("-" * 70)

        readme_path = PROJECT_ROOT / "README.md"
        errors = []

        if not readme_path.exists():
            errors.append("  README.md not found")
        else:
            with open(readme_path, "r", encoding="utf-8") as f:
                readme_content = f.read()

            referenced_files = re.findall(r'\[([^\]]+)\]\(([^)]+\.py)\)', readme_content)
            for label, file_path in referenced_files:
                if file_path.startswith("http"):
                    continue
                full_path = PROJECT_ROOT / file_path
                if not full_path.exists():
                    errors.append(
                        f"  README references '{label}' at '{file_path}' but file does not exist"
                    )

            script_patterns = [
                (r"docker build -t ([\w_]+) \.", "Docker build command"),
                (r"docker run -p \d+:\d+ -t ([\w_]+)", "Docker run command"),
            ]

            for pattern, desc in script_patterns:
                if not re.search(pattern, readme_content):
                    errors.append(f"  Missing expected {desc} in README")

            dockerfile_path = PROJECT_ROOT / "Dockerfile"
            if dockerfile_path.exists():
                with open(dockerfile_path, "r", encoding="utf-8") as f:
                    dockerfile_content = f.read()

                if "EXPOSE 5000" in dockerfile_content:
                    if "docker run -p 5000:5000" not in readme_content:
                        errors.append(
                            "  Dockerfile exposes port 5000 but README run command doesn't map it correctly"
                        )

        if errors:
            self.add_result(
                "README Consistency Check",
                False,
                f"Found {len(errors)} issue(s):\n" + "\n".join(errors)
            )
        else:
            self.add_result(
                "README Consistency Check",
                True,
                "README references and commands are consistent with the codebase"
            )
        print(self.results[-1])
        print()

    def print_summary(self) -> bool:
        print("=" * 70)
        print("CI Check Summary")
        print("=" * 70)

        passed = [r for r in self.results if r.passed]
        failed = [r for r in self.results if not r.passed]

        print(f"Total checks: {len(self.results)}")
        print(f"Passed: {len(passed)}")
        print(f"Failed: {len(failed)}")
        print()

        if failed:
            print("Failed checks:")
            for result in failed:
                print(f"  - {result.name}")
                if result.message:
                    for line in result.message.split("\n")[1:]:
                        print(f"    {line}")
            print()

        all_passed = len(failed) == 0
        if all_passed:
            print("All CI checks passed! ✓")
        else:
            print("Some CI checks failed! ✗")

        print("=" * 70)
        return all_passed


def main():
    parser = argparse.ArgumentParser(
        description="CI Quality Checks for Water Potability ML Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available checks (use with --only):
  syntax   - Python syntax validation
  model    - Model directory structure validation
  sample   - Prediction sample construction validation
  readme   - README command consistency validation

Additional options:
  --deep-import  Run deep script import check (subprocess-isolated, may have side effects)

Examples:
  python ci_checks.py              # Run all checks (light import check)
  python ci_checks.py --deep-import  # Run only deep import check
  python ci_checks.py --only model  # Run only model directory check
        """,
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=list(CHECK_NAMES.keys()),
        default=None,
        help="Run only the specified check",
    )
    parser.add_argument(
        "--deep-import",
        action="store_true",
        default=False,
        help="Run deep script import check (subprocess-isolated)",
    )
    args = parser.parse_args()

    checker = CIChecker(only_check=args.only, deep_import=args.deep_import)
    success = checker.run_all()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
