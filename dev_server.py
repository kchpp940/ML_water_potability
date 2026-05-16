import os
import sys
import argparse
import subprocess

from config import settings


def check_model_directory(model_dir: str) -> bool:
    if not os.path.isdir(model_dir):
        print(f"Error: Model directory not found at {model_dir}")
        print("Please run: python get_model_for_production.py")
        return False

    required_files = ["MLmodel", "model.pkl"]
    for f in required_files:
        fpath = os.path.join(model_dir, f)
        if not os.path.isfile(fpath):
            print(f"Error: Required file {f} not found in {model_dir}")
            return False

    print(f"Model directory check passed: {model_dir}")
    return True


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Start local development server for Water Potability API",
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        type=str,
        help="Host to bind the server",
    )
    parser.add_argument(
        "--port",
        default=settings.port,
        type=int,
        help="Port to bind the server",
    )
    parser.add_argument(
        "--model-dir",
        default=settings.model_dir_local,
        type=str,
        help="Directory containing the production model",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip model directory validation",
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable auto-reload on code changes",
    )

    args = parser.parse_args()

    if not args.skip_check:
        if not check_model_directory(args.model_dir):
            sys.exit(1)

    print(f"Starting server on http://{args.host}:{args.port}")
    print(f"Info endpoint: http://{args.host}:{args.port}/info")
    print(f"Predict endpoint: http://{args.host}:{args.port}/predict")
    print(f"Docs: http://{args.host}:{args.port}/docs")

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if not args.no_reload:
        cmd.append("--reload")

    subprocess.run(cmd)


if __name__ == "__main__":
    main()
