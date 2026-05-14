import json
import os
import sys
import argparse
from typing import List, Dict, Any

import requests


DEFAULT_TEST_SAMPLES = [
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
        "ph": 5.584086638456089,
        "Hardness": 188.3133237696164,
        "Solids": 28748.68773904612,
        "Chloramines": 7.54486878877965,
        "Sulfate": 326.6783629116736,
        "Conductivity": 280.4679159334877,
        "Organic_carbon": 8.399734640152758,
        "Trihalomethanes": 54.917861841994466,
        "Turbidity": 2.5597082275565217
    },
    {
        "ph": 10.223862164528773,
        "Hardness": 248.07173527013992,
        "Solids": 28749.716543528233,
        "Chloramines": 7.5134084658313025,
        "Sulfate": 393.66339551509645,
        "Conductivity": 283.6516335078445,
        "Organic_carbon": 13.789695317519886,
        "Trihalomethanes": 84.60355617402357,
        "Turbidity": 2.672988736934779
    },
    {
        "ph": 8.635848718500734,
        "Hardness": 203.36152258457054,
        "Solids": 13672.091763901635,
        "Chloramines": 4.563008685599703,
        "Sulfate": 303.3097711592812,
        "Conductivity": 474.60764494244853,
        "Organic_carbon": 12.36381669870525,
        "Trihalomethanes": 62.798308962925155,
        "Turbidity": 4.401424715445482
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
    },
    {
        "ph": 7.119824384264552,
        "Hardness": 156.70499334039215,
        "Solids": 18730.813653342713,
        "Chloramines": 3.6060360905057203,
        "Sulfate": 282.3440504739606,
        "Conductivity": 347.71502726194376,
        "Organic_carbon": 15.929535908825699,
        "Trihalomethanes": 79.5007783369744,
        "Turbidity": 3.445756223321899
    },
    {
        "ph": 7.49623220797336,
        "Hardness": 205.34498215818513,
        "Solids": 28388.00488673697,
        "Chloramines": 5.072557773840631,
        "Sulfate": None,
        "Conductivity": 444.6453523327066,
        "Organic_carbon": 13.228311099224527,
        "Trihalomethanes": 70.30021264692436,
        "Turbidity": 4.777382337225378
    },
    {
        "ph": 6.347271760539316,
        "Hardness": 186.73288066057614,
        "Solids": 41065.23476453935,
        "Chloramines": 9.629596276480584,
        "Sulfate": 364.4876872467604,
        "Conductivity": 516.743281893657,
        "Organic_carbon": 11.539781191539419,
        "Trihalomethanes": 75.07161728663777,
        "Turbidity": 4.376348290691898
    },
    {
        "ph": 8.099124189298397,
        "Hardness": 224.23625939355776,
        "Solids": 19909.541732292393,
        "Chloramines": 9.275883602694089,
        "Sulfate": None,
        "Conductivity": 418.6062130644815,
        "Organic_carbon": 16.868636929550973,
        "Trihalomethanes": 66.42009251176368,
        "Turbidity": 3.0559337496641685
    }
]


def load_test_samples(file_path: str = None) -> List[Dict[str, Any]]:
    """
    Load test samples from a JSON file or use default samples.
    
    Args:
        file_path: Path to JSON file containing test samples
        
    Returns:
        List of test sample dictionaries
    """
    if file_path:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Test samples file not found: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        if not isinstance(samples, list):
            raise ValueError("Test samples file must contain a list of objects")
        return samples
    return DEFAULT_TEST_SAMPLES


def send_request(url: str, sample: Dict[str, Any], timeout: int = 10) -> Dict[str, Any]:
    """
    Send a single POST request to the prediction endpoint.
    
    Args:
        url: Full API endpoint URL
        sample: Test sample dictionary
        timeout: Request timeout in seconds
        
    Returns:
        Dictionary with request result
    """
    headers = {"Content-Type": "application/json"}
    
    try:
        response = requests.post(
            url,
            data=json.dumps(sample),
            headers=headers,
            timeout=timeout
        )
        return {
            "success": True,
            "status_code": response.status_code,
            "response": response.json() if response.content else {},
            "sample": sample
        }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timeout",
            "sample": sample
        }
    except requests.exceptions.ConnectionError as e:
        return {
            "success": False,
            "error": f"Connection error: {str(e)}",
            "sample": sample
        }
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "error": f"Request failed: {str(e)}",
            "sample": sample
        }
    except json.JSONDecodeError:
        return {
            "success": False,
            "error": "Invalid JSON response",
            "status_code": response.status_code,
            "sample": sample
        }


def print_result(result: Dict[str, Any], index: int) -> None:
    """
    Print the result of a single request.
    
    Args:
        result: Result dictionary from send_request
        index: Request index
    """
    print(f"\n{'='*60}")
    print(f"Request #{index + 1}")
    print(f"{'='*60}")
    print(f"Sample: {json.dumps(result['sample'], indent=2)}")
    
    if result["success"]:
        print(f"Status Code: {result['status_code']}")
        print(f"Response: {json.dumps(result['response'], indent=2)}")
    else:
        print(f"ERROR: {result['error']}")


def run_tests(url: str, samples: List[Dict[str, Any]], num_requests: int) -> Dict[str, int]:
    """
    Run all tests and return summary.
    
    Args:
        url: API endpoint URL
        samples: List of test samples
        num_requests: Number of requests to send
        
    Returns:
        Summary dictionary with success/failure counts
    """
    successes = 0
    failures = 0
    
    for i in range(num_requests):
        sample_index = i % len(samples)
        sample = samples[sample_index]
        
        result = send_request(url, sample)
        print_result(result, i)
        
        if result["success"] and result["status_code"] == 200:
            successes += 1
        else:
            failures += 1
    
    return {"successes": successes, "failures": failures}


def print_summary(summary: Dict[str, int], total: int) -> None:
    """
    Print a summary of test results.
    
    Args:
        summary: Dictionary with success/failure counts
        total: Total number of requests
    """
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total requests: {total}")
    print(f"Successful: {summary['successes']}")
    print(f"Failed: {summary['failures']}")
    print(f"Success rate: {summary['successes']/total*100:.1f}%")
    print(f"{'='*60}")


def main():
    default_url = os.environ.get("WATER_POTABILITY_API_URL", "http://localhost:8000/predict")
    default_num_requests = int(os.environ.get("WATER_POTABILITY_NUM_REQUESTS", "5"))
    
    parser = argparse.ArgumentParser(
        description="Test Water Potability Prediction API",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--url",
        default=default_url,
        type=str,
        help="API endpoint URL (env: WATER_POTABILITY_API_URL)"
    )
    
    parser.add_argument(
        "--samples-file",
        default=None,
        type=str,
        help="Path to JSON file containing test samples"
    )
    
    parser.add_argument(
        "--num-requests",
        default=default_num_requests,
        type=int,
        help="Number of requests to send (env: WATER_POTABILITY_NUM_REQUESTS)"
    )
    
    parser.add_argument(
        "--timeout",
        default=10,
        type=int,
        help="Request timeout in seconds"
    )
    
    args = parser.parse_args()
    
    print(f"Testing API: {args.url}")
    print(f"Number of requests: {args.num_requests}")
    
    try:
        samples = load_test_samples(args.samples_file)
        print(f"Loaded {len(samples)} test samples")
    except Exception as e:
        print(f"Error loading test samples: {str(e)}", file=sys.stderr)
        sys.exit(1)
    
    if args.num_requests <= 0:
        print("Error: num-requests must be a positive integer", file=sys.stderr)
        sys.exit(1)
    
    summary = run_tests(args.url, samples, args.num_requests)
    print_summary(summary, args.num_requests)
    
    if summary["failures"] > 0:
        sys.exit(1)
    
    print("\nAll tests passed!")
    sys.exit(0)


if __name__ == "__main__":
    main()
