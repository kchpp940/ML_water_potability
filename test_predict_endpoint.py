#!/usr/bin/env python3
import sys
import json
import requests
import time
import subprocess
import atexit
import os

BASE_URL = "http://127.0.0.1:8000"
server_process = None


def start_server():
    global server_process
    print("Starting FastAPI server...")
    
    log_file = open("server.log", "w")
    server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=log_file,
        stderr=log_file
    )
    
    max_wait = 10
    for i in range(max_wait):
        time.sleep(1)
        try:
            response = requests.get(f"{BASE_URL}/info", timeout=2)
            if response.status_code == 200:
                print(f"Server started successfully after {i+1} seconds.")
                return True
        except Exception:
            pass
    
    print(f"Server failed to start within {max_wait} seconds.")
    print("Checking server log...")
    log_file.close()
    if os.path.exists("server.log"):
        with open("server.log", "r") as f:
            print(f.read())
    return False


def cleanup():
    global server_process
    if server_process:
        print("\nStopping server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
        print("Server stopped.")


atexit.register(cleanup)


def test_request(name, data, expected_status=None, check_error=False, use_raw_json=None):
    print(f"{'='*60}")
    print(f"Test: {name}")
    print(f"{'='*60}")
    
    if use_raw_json:
        json_str = use_raw_json
        print(f"Request (raw JSON): {json_str}")
        headers = {"Content-Type": "application/json"}
        response = requests.post(
            f"{BASE_URL}/predict", 
            data=json_str, 
            headers=headers,
            timeout=10
        )
    else:
        print(f"Request: {json.dumps(data, indent=2)}")
        response = requests.post(f"{BASE_URL}/predict", json=data, timeout=10)
    
    print(f"Status Code: {response.status_code}")
    
    try:
        result = response.json()
        print(f"Response: {json.dumps(result, indent=2, ensure_ascii=False)}")
    except Exception:
        print(f"Response Text: {response.text}")
        result = {}
    
    if expected_status:
        assert response.status_code == expected_status, \
            f"Expected status {expected_status}, got {response.status_code}"
    
    if check_error:
        assert "error" in result, "Expected error in response"
    
    print("✓ PASSED\n")
    return True


def main():
    if not start_server():
        return False
    
    tests = [
        {
            "name": "1. 完整字段请求",
            "data": {
                "ph": 7.0,
                "Hardness": 200.0,
                "Solids": 20000.0,
                "Chloramines": 7.0,
                "Sulfate": 350.0,
                "Conductivity": 500.0,
                "Organic_carbon": 15.0,
                "Trihalomethanes": 80.0,
                "Turbidity": 4.0
            },
            "expected_status": 200
        },
        {
            "name": "2. 缺字段请求（只提供部分字段）",
            "data": {
                "ph": 7.0,
                "Hardness": 200.0
            },
            "expected_status": 200
        },
        {
            "name": "3. 全空请求（不提供任何字段）",
            "data": {},
            "expected_status": 400,
            "check_error": True
        },
        {
            "name": "4. 字符串值请求",
            "data": {
                "ph": "invalid_string",
                "Hardness": 200.0
            },
            "expected_status": 400,
            "check_error": True
        },
        {
            "name": "5. inf 值请求（使用原始 JSON）",
            "use_raw_json": '{"ph": 7.0, "Hardness": Infinity}',
            "expected_status": 400
        },
        {
            "name": "6. -inf 值请求（使用原始 JSON）",
            "use_raw_json": '{"ph": 7.0, "Hardness": -Infinity}',
            "expected_status": 400
        }
    ]
    
    results = []
    for test in tests:
        try:
            if "use_raw_json" in test:
                result = test_request(
                    name=test["name"],
                    data={},
                    expected_status=test.get("expected_status"),
                    check_error=test.get("check_error", False),
                    use_raw_json=test.get("use_raw_json")
                )
            else:
                result = test_request(
                    name=test["name"],
                    data=test["data"],
                    expected_status=test.get("expected_status"),
                    check_error=test.get("check_error", False)
                )
            results.append(result)
        except Exception as e:
            print(f"✗ FAILED: {e}\n")
            results.append(False)
    
    print("\n" + "="*60)
    print(f"Summary: {sum(results)}/{len(results)} tests passed")
    print("="*60)
    
    return all(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
