import json
import sys
import argparse
from typing import Dict, Any

import requests

from config import settings


def check_info_endpoint(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/info"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        info = response.json()
        print(f"✓ Info endpoint: {info}")
        return True
    except Exception as e:
        print(f"✗ Info endpoint check failed: {e}")
        return False


def test_default_sample(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/predict"
    print(f"\nTesting with default sample from config:")
    print(f"  Input: {settings.default_sample}")
    try:
        headers = {"Content-type": "application/json"}
        response = requests.post(
            url,
            data=json.dumps(settings.default_sample),
            headers=headers,
            timeout=10,
        )
        response.raise_for_status()
        result = response.json()
        print(f"  Output: {result}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Quick smoke test for Water Potability API",
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        type=str,
        help="Server host",
    )
    parser.add_argument(
        "--port",
        default=settings.port,
        type=int,
        help="Server port",
    )

    args = parser.parse_args()

    print(f"Running smoke test on http://{args.host}:{args.port}")
    print(f"Using config: {settings.app_name} v{settings.version}\n")

    if not check_info_endpoint(args.host, args.port):
        print("\nServer is not responding. Is it running?")
        print("  Start server with: python dev_server.py")
        sys.exit(1)

    if not test_default_sample(args.host, args.port):
        print("\nPredict endpoint failed. Check server logs for details.")
        sys.exit(1)

    print("\n✓ All smoke tests passed!")
    print("\nFor batch testing with dataset, run:")
    print(f"  python test_post_request.py --num_requests 20")
    sys.exit(0)


if __name__ == "__main__":
    main()
