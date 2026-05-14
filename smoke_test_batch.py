#!/usr/bin/env python3
"""
Smoke test script for Water Potability API.

Tests the following endpoints:
- GET /info: Application information
- POST /predict: Single sample prediction
- POST /predict/batch: Batch prediction with same logic as single /predict

Batch endpoint processes each sample using the same logic as /predict.
Samples are processed in isolation - if a sample fails (due to unexpected
errors), only that sample is marked as failed, while other samples continue
to be processed.

For each sample in a batch request, the response includes:
- index: Index of the sample in the original request
- success: Whether the prediction succeeded
- Potability: Prediction result (0 or 1), null if failed
- missing_fields_count: Number of missing (null/NaN) fields in the input
- error_message: Error description if failed, null otherwise

Usage examples:
    # Local environment (port 8000)
    python3 smoke_test_batch.py --base-url http://localhost:8000 --env local
    
    # Container environment (port 5000)
    python3 smoke_test_batch.py --base-url http://localhost:5000 --env container
    
    # Print only example requests without running tests
    python3 smoke_test_batch.py --examples-only
    
    # Use custom test samples
    python3 smoke_test_batch.py --samples-file my_samples.json

Environment variables:
    WATER_POTABILITY_API_BASE_URL: Default base URL (default: http://localhost:8000)
    WATER_POTABILITY_ENV: Environment name (default: local)
"""
import json
import os
import sys
import argparse
from typing import List, Dict, Any

import requests

DEFAULT_BATCH_SAMPLES = [
    {
        "ph": 8.316765884214679,
        "Hardness": 214.37339408562252,
        "Solids": 22018.417440775294,
        "Chloramines": 8.05933237743854,
        "Sulfate": 356.88613564305666,
        "Conductivity": 363.2665161642437,
        "Organic_carbon": 18.436524495493302,
        "Trihalomethanes": 100.34167436508008,
        "Turbidity": 4.628770536837084
    },
    {
        "ph": 9.092223456290965,
        "Hardness": 181.10150923612525,
        "Solids": 17978.98633892625,
        "Chloramines": 6.546599974207941,
        "Sulfate": 310.13573752420444,
        "Conductivity": 398.41081338184466,
        "Organic_carbon": 11.558279443446395,
        "Trihalomethanes": 31.997992727424737,
        "Turbidity": 4.075075425430034
    },
    {
        "ph": 7.0,
        "Hardness": 200.0,
        "Solids": 15000.0,
        "Chloramines": 7.0,
        "Sulfate": None,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 4.0
    },
    {
        "ph": 6.5,
        "Hardness": 180.0,
        "Solids": 18000.0,
        "Chloramines": 6.5,
        "Sulfate": 300.0,
        "Conductivity": None,
        "Organic_carbon": None,
        "Trihalomethanes": 55.0,
        "Turbidity": 3.8
    },
    {
        "ph": 3.71608007538699,
        "Hardness": 129.42292051494425,
        "Solids": 18630.057857970347,
        "Chloramines": 6.635245883862,
        "Sulfate": None,
        "Conductivity": 592.8853591348523,
        "Organic_carbon": 15.180013116357259,
        "Trihalomethanes": 56.32907628451764,
        "Turbidity": 4.500656274942408
    }
]

EXPECTED_MISSING_COUNTS = [0, 0, 1, 2, 1]

EXAMPLE_SINGLE_REQUEST = {
    "ph": 8.316765884214679,
    "Hardness": 214.37339408562252,
    "Solids": 22018.417440775294,
    "Chloramines": 8.05933237743854,
    "Sulfate": 356.88613564305666,
    "Conductivity": 363.2665161642437,
    "Organic_carbon": 18.436524495493302,
    "Trihalomethanes": 100.34167436508008,
    "Turbidity": 4.628770536837084
}

EXAMPLE_BATCH_REQUEST = {
    "samples": [
        {
            "ph": 8.316765884214679,
            "Hardness": 214.37339408562252,
            "Solids": 22018.417440775294,
            "Chloramines": 8.05933237743854,
            "Sulfate": 356.88613564305666,
            "Conductivity": 363.2665161642437,
            "Organic_carbon": 18.436524495493302,
            "Trihalomethanes": 100.34167436508008,
            "Turbidity": 4.628770536837084
        },
        {
            "ph": 3.71608007538699,
            "Hardness": 129.42292051494425,
            "Solids": 18630.057857970347,
            "Chloramines": 6.635245883862,
            "Sulfate": None,
            "Conductivity": 592.8853591348523,
            "Organic_carbon": 15.180013116357259,
            "Trihalomethanes": 56.32907628451764,
            "Turbidity": 4.500656274942408
        }
    ]
}


def load_samples(file_path: str = None) -> List[Dict[str, Any]]:
    if file_path:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Test samples file not found: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        if not isinstance(samples, list):
            raise ValueError("Test samples file must contain a list of objects")
        return samples
    return DEFAULT_BATCH_SAMPLES


def print_separator(char: str = "=", length: int = 70) -> None:
    print(char * length)


def test_info_endpoint(base_url: str, timeout: int) -> bool:
    print_separator()
    print("Test 1: GET /info endpoint")
    print_separator()
    
    try:
        response = requests.get(f"{base_url}/info", timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            print(f"Status: {response.status_code}")
            print(f"Response: {json.dumps(data, indent=2)}")
            if "app_name" in data and "version" in data:
                print("✓ /info endpoint is working")
                return True
        print(f"✗ /info endpoint failed: {response.status_code}")
        return False
    except Exception as e:
        print(f"✗ /info endpoint error: {e}")
        return False


def test_single_predict_endpoint(base_url: str, timeout: int) -> bool:
    print_separator()
    print("Test 2: POST /predict endpoint (single sample)")
    print_separator()
    
    headers = {"Content-Type": "application/json"}
    payload = EXAMPLE_SINGLE_REQUEST
    
    print(f"Request: {json.dumps(payload, indent=2)}")
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json=payload,
            headers=headers,
            timeout=timeout
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response: {json.dumps(data, indent=2)}")
            if "Potability" in data and data["Potability"] in [0, 1]:
                print("✓ /predict endpoint is working")
                return True
        print(f"✗ /predict endpoint failed: {response.status_code}")
        return False
    except Exception as e:
        print(f"✗ /predict endpoint error: {e}")
        return False


def test_batch_predict_endpoint(base_url: str, samples: List[Dict[str, Any]], timeout: int) -> bool:
    print_separator()
    print("Test 3: POST /predict/batch endpoint (same logic as single /predict)")
    print_separator()
    
    headers = {"Content-Type": "application/json"}
    payload = {"samples": samples}
    
    print(f"Number of samples in batch: {len(samples)}")
    print("Verifying: same success/failure as calling /predict for each sample")
    
    try:
        single_results = []
        for i, sample in enumerate(samples):
            try:
                single_resp = requests.post(
                    f"{base_url}/predict",
                    json=sample,
                    headers=headers,
                    timeout=timeout
                )
                single_success = single_resp.status_code == 200
                single_prediction = single_resp.json().get("Potability") if single_success else None
                single_results.append({
                    "success": single_success,
                    "Potability": single_prediction
                })
            except Exception:
                single_results.append({
                    "success": False,
                    "Potability": None
                })
        
        response = requests.post(
            f"{base_url}/predict/batch",
            json=payload,
            headers=headers,
            timeout=timeout
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"✗ /predict/batch endpoint failed: {response.status_code}")
            return False
        
        data = response.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        
        required_fields = ["total_samples", "successful", "failed", "results"]
        for field in required_fields:
            if field not in data:
                print(f"✗ Missing field in response: {field}")
                return False
        
        if data["total_samples"] != len(samples):
            print(f"✗ total_samples mismatch: expected {len(samples)}, got {data['total_samples']}")
            return False
        
        if data["successful"] + data["failed"] != data["total_samples"]:
            print(f"✗ successful + failed should equal total_samples")
            return False
        
        all_consistent = True
        for i, result in enumerate(data["results"]):
            required_result_fields = ["index", "success", "Potability", "missing_fields_count", "error_message"]
            for field in required_result_fields:
                if field not in result:
                    print(f"✗ Missing field in result #{i}: {field}")
                    return False
            
            if result["index"] != i:
                print(f"✗ Index mismatch: expected {i}, got {result['index']}")
                return False
            
            if result["success"] != single_results[i]["success"]:
                print(f"✗ Consistency check failed for sample #{i}:")
                print(f"   /predict success={single_results[i]['success']}, /predict/batch success={result['success']}")
                all_consistent = False
                continue
            
            if result["success"]:
                if result["Potability"] != single_results[i]["Potability"]:
                    print(f"✗ Potability mismatch for sample #{i}:")
                    print(f"   /predict={single_results[i]['Potability']}, /predict/batch={result['Potability']}")
                    all_consistent = False
                if result["error_message"] is not None:
                    print(f"✗ error_message should be None for successful result #{i}")
                    all_consistent = False
            else:
                if result["Potability"] is not None:
                    print(f"✗ Potability should be null for failed result #{i}")
                    all_consistent = False
                if result["error_message"] is None or result["error_message"] == "":
                    print(f"✗ error_message should contain error description for failed result #{i}")
                    all_consistent = False
            
            if not isinstance(result["missing_fields_count"], int):
                print(f"✗ missing_fields_count should be an integer in result #{i}")
                all_consistent = False
            
            if result["missing_fields_count"] < 0 or result["missing_fields_count"] > 9:
                print(f"✗ missing_fields_count out of range (0-9) in result #{i}: {result['missing_fields_count']}")
                all_consistent = False
        
        if samples is DEFAULT_BATCH_SAMPLES:
            for i, expected in enumerate(EXPECTED_MISSING_COUNTS):
                if i < len(data["results"]) and data["results"][i]["missing_fields_count"] != expected:
                    print(f"✗ missing_fields_count mismatch for sample #{i}:")
                    print(f"   expected={expected}, got={data['results'][i]['missing_fields_count']}")
                    all_consistent = False
        
        success_count = sum(1 for r in data["results"] if r["success"])
        fail_count = sum(1 for r in data["results"] if not r["success"])
        
        if success_count != data["successful"]:
            print(f"✗ successful count mismatch: summary={data['successful']}, actual={success_count}")
            all_consistent = False
        
        if fail_count != data["failed"]:
            print(f"✗ failed count mismatch: summary={data['failed']}, actual={fail_count}")
            all_consistent = False
        
        if all_consistent:
            print("✓ Consistency verified: batch uses same logic as single /predict")
        
        print("✓ /predict/batch endpoint is working")
        print(f"  - Total samples: {data['total_samples']}")
        print(f"  - Successful: {data['successful']}")
        print(f"  - Failed: {data['failed']}")
        return all_consistent
        
    except Exception as e:
        print(f"✗ /predict/batch endpoint error: {e}")
        return False


def print_examples(base_url: str) -> None:
    print_separator()
    print("Example Requests")
    print_separator()
    
    print("\n1. Single prediction (POST /predict):")
    print(f"   curl -X POST {base_url}/predict \\\n"
          f"        -H 'Content-Type: application/json' \\\n"
          f"        -d '{json.dumps(EXAMPLE_SINGLE_REQUEST)}'")
    
    print("\n2. Batch prediction (POST /predict/batch):")
    print(f"   curl -X POST {base_url}/predict/batch \\\n"
          f"        -H 'Content-Type: application/json' \\\n"
          f"        -d '{json.dumps(EXAMPLE_BATCH_REQUEST)}'")


def main():
    default_base_url = os.environ.get("WATER_POTABILITY_API_BASE_URL", "http://localhost:8000")
    default_env = os.environ.get("WATER_POTABILITY_ENV", "local")
    
    parser = argparse.ArgumentParser(
        description="Smoke test for Water Potability API (including batch endpoint)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--base-url",
        default=default_base_url,
        type=str,
        help="Base API URL (env: WATER_POTABILITY_API_BASE_URL)"
    )
    
    parser.add_argument(
        "--env",
        default=default_env,
        type=str,
        choices=["local", "container"],
        help="Environment type (for informative output)"
    )
    
    parser.add_argument(
        "--samples-file",
        default=None,
        type=str,
        help="Path to JSON file containing test samples for batch"
    )
    
    parser.add_argument(
        "--timeout",
        default=30,
        type=int,
        help="Request timeout in seconds"
    )
    
    parser.add_argument(
        "--examples-only",
        action="store_true",
        help="Only print example requests, don't run tests"
    )
    
    args = parser.parse_args()
    
    base_url = args.base_url.rstrip("/")
    
    if args.examples_only:
        print_examples(base_url)
        sys.exit(0)
    
    print_separator()
    print(f"Water Potability API Smoke Test")
    print(f"Environment: {args.env}")
    print(f"Base URL: {base_url}")
    print_separator()
    
    try:
        samples = load_samples(args.samples_file)
        print(f"Loaded {len(samples)} test samples for batch testing")
    except Exception as e:
        print(f"Error loading test samples: {str(e)}", file=sys.stderr)
        sys.exit(1)
    
    all_passed = True
    
    if not test_info_endpoint(base_url, args.timeout):
        all_passed = False
    
    if not test_single_predict_endpoint(base_url, args.timeout):
        all_passed = False
    
    if not test_batch_predict_endpoint(base_url, samples, args.timeout):
        all_passed = False
    
    print_examples(base_url)
    
    print_separator()
    print("SUMMARY")
    print_separator()
    
    if all_passed:
        print("✓ All tests passed!")
        print(f"  Environment: {args.env}")
        print(f"  Base URL: {base_url}")
        sys.exit(0)
    else:
        print("✗ Some tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
