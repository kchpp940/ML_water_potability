#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys

from config import settings, TROUBLESHOOTING_GUIDE


START_CMD = f"uvicorn app:app --host 0.0.0.0 --port {settings.api_port} --reload"


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║            Water Potability ML - Developer Entry            ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_success(message: str):
    print(f"\n✅ {message}")


def print_error(message: str):
    print(f"\n❌ {message}")


def print_info(message: str):
    print(f"\nℹ️  {message}")


def print_troubleshooting(error_key: str):
    if error_key in TROUBLESHOOTING_GUIDE:
        guide = TROUBLESHOOTING_GUIDE[error_key]
        print(f"\n🔧 Troubleshooting: {guide['symptom']}")
        print("  Possible causes:")
        for cause in guide["causes"]:
            print(f"    • {cause}")
        print("  Solutions:")
        for solution in guide["solutions"]:
            print(f"    → {solution}")


def check_dependencies() -> bool:
    print_info("Checking Python dependencies...")
    required_packages = [
        "fastapi",
        "uvicorn",
        "mlflow",
        "numpy",
        "pandas",
        "scikit-learn",
        "requests",
        "pydantic",
        "pydantic_settings",
    ]
    missing = []
    for pkg in required_packages:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
    if missing:
        print_error(f"Missing dependencies: {', '.join(missing)}")
        print_troubleshooting("dependency_error")
        return False
    print_success("All dependencies are installed")
    return True


def check_model_directory() -> bool:
    print_info("Checking model directory...")
    model_dir = settings.model_dir
    if not os.path.exists(model_dir):
        print_error(f"Model directory not found: {model_dir}")
        print_troubleshooting("model_not_found")
        return False
    required_files = ["MLmodel", "model.pkl"]
    missing_files = []
    for f in required_files:
        if not os.path.exists(os.path.join(model_dir, f)):
            missing_files.append(f)
    if missing_files:
        print_error(f"Missing model files: {', '.join(missing_files)}")
        print_troubleshooting("model_not_found")
        return False
    print_success(f"Model directory is valid: {model_dir}")
    return True


def check_dataset() -> bool:
    print_info("Checking dataset...")
    if not os.path.exists(settings.dataset_path):
        print_error(f"Dataset not found: {settings.dataset_path}")
        print_troubleshooting("dataset_missing")
        return False
    print_success(f"Dataset found: {settings.dataset_path}")
    return True


def check_port() -> None:
    print_info(f"Checking port {settings.api_port} status...")
    try:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            result = s.connect_ex(("127.0.0.1", settings.api_port))
            if result == 0:
                print_warning(f"Port {settings.api_port} is already in use")
                print_info("  → Service may already be running, you can skip to: python dev_entry.py test")
                print_info("  → Or use a different port when starting: uvicorn app:app --port <port>")
                return
    except Exception:
        pass
    print_success(f"Port {settings.api_port} is available")


def run_checks() -> bool:
    print("=" * 60)
    print("Running Environment Checks")
    print("=" * 60)
    checks = [
        check_dependencies(),
        check_model_directory(),
        check_dataset(),
    ]
    all_passed = all(checks)
    check_port()
    if all_passed:
        print_success("All environment checks passed!")
    else:
        print_error("Some environment checks failed. Please fix them before proceeding.")
    return all_passed


def print_start_instructions():
    print("\n" + "=" * 60)
    print("Start Commands")
    print("=" * 60)
    print_info("Local development:")
    print(f"\n  {START_CMD}")
    print_info("\nDocker deployment:")
    print("\n  docker build -t fastapi_water_potability .")
    print("  docker run -p 5000:5000 -t fastapi_water_potability")
    print("\nAfter startup, access:")
    print(f"  • API endpoint: http://0.0.0.0:{settings.api_port}")
    print(f"  • Interactive docs: http://0.0.0.0:{settings.api_port}/docs")


def show_start_commands():
    print_banner()
    print_start_instructions()


def run_smoke_test():
    print_info("Running smoke test via test_post_request.py...")
    cmd = [sys.executable, "test_post_request.py", "--num_requests", "3"]
    print(f"Command: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        print_success("Smoke test completed!")
    except subprocess.CalledProcessError as e:
        print_error(f"Smoke test failed: {e}")
        print_info("Make sure the server is running first. Start it with:")
        print(f"  {START_CMD}")


def show_config():
    print("=" * 60)
    print("Current Configuration")
    print("=" * 60)
    config_dict = {
        "app_name": settings.app_name,
        "version": settings.version,
        "api_port": settings.api_port,
        "model_dir": settings.model_dir,
        "dataset_path": settings.dataset_path,
        "default_sample": settings.default_sample,
        "start_command": START_CMD,
    }
    print(json.dumps(config_dict, indent=2))


def show_troubleshooting():
    print("=" * 60)
    print("Troubleshooting Guide")
    print("=" * 60)
    for key, guide in TROUBLESHOOTING_GUIDE.items():
        print(f"\n🔧 {guide['symptom']}")
        print("  Possible causes:")
        for cause in guide["causes"]:
            print(f"    • {cause}")
        print("  Solutions:")
        for solution in guide["solutions"]:
            print(f"    → {solution}")


def main():
    parser = argparse.ArgumentParser(
        description="Water Potability ML - Developer Entry Point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dev_entry.py check          # Run environment checks
  python dev_entry.py start          # Show start commands (local + Docker)
  python dev_entry.py test           # Run smoke tests via test_post_request.py
  python dev_entry.py config         # Show current configuration
  python dev_entry.py troubleshoot   # Show troubleshooting guide

Note: This is a thin wrapper. It only checks, prompts, and delegates.
It does NOT manage the server lifecycle - run the printed commands directly.
        """,
    )
    parser.add_argument(
        "command",
        choices=["check", "start", "test", "config", "troubleshoot"],
        help="Command to execute",
    )
    args = parser.parse_args()
    if args.command == "check":
        print_banner()
        if run_checks():
            print_start_instructions()
    elif args.command == "start":
        show_start_commands()
    elif args.command == "test":
        print_banner()
        run_smoke_test()
    elif args.command == "config":
        show_config()
    elif args.command == "troubleshoot":
        show_troubleshooting()


if __name__ == "__main__":
    main()
