# ML application for water potability classification


## Dataset Info
* The source of the dataset is the following [repo](https://github.com/MainakRepositor/Datasets/tree/master)
* The task is a binary classification task to predict the water potability given the different feature measurements of the water quality
* The dataset sample contains about 3.2K samples


## Repo Info
* This repo contains a water potability Machine Learning FastAPI application deployment
* For the MLOps, MLFlow has been utilized
* For deployment, an API has been developed and deployed using FastAPI and docker
* For the training, the dataset is split into 90% - 10% for train and test sets respectively
* For getting the latest model from the mlflow logs for production, use the script [get_model_for_production.py](get_model_for_production.py)
* The python packages are listed in [requirements.txt](requirements.txt)
* The docker container can be deployed using [Dockerfile](Dockerfile)
* For training and logging the model, use the [modeling/ml_model_dev.py](modeling/ml_model_dev.py) script
* The FastAPI app deployment code is in [app.py](app.py) script
* To test the deployed FastAPI app on a local machine, the [test_post_request.py](test_post_request.py) script can be used


## API Endpoints

### `GET /info`
Returns application information.

**Response:**
```json
{
  "app_name": "Water Potability API",
  "version": "2024.02.07"
}
```

**Example:**
```bash
curl http://localhost:8000/info
```


### `POST /predict`
Single sample prediction. Predict water potability for one water quality sample.

**Request Model - WaterPotabilityDataItem:**
```json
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
}
```

All fields are optional and default to `null` (NaN) if omitted.

**Response:**
```json
{
  "Potability": 0
}
```
- `Potability`: 0 (not potable) or 1 (potable)

**Example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "ph": 8.316765884214679,
    "Hardness": 214.37339408562252,
    "Solids": 22018.417440775294,
    "Chloramines": 8.05933237743854,
    "Sulfate": 356.88613564305666,
    "Conductivity": 363.2665161642437,
    "Organic_carbon": 18.436524495493302,
    "Trihalomethanes": 100.34167436508008,
    "Turbidity": 4.628770536837084
  }'
```


### `POST /predict/batch`
Batch prediction. Predict water potability for multiple water quality samples.

**Request Model - WaterPotabilityBatchRequest:**
```json
{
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
      "Sulfate": null,
      "Conductivity": 592.8853591348523,
      "Organic_carbon": 15.180013116357259,
      "Trihalomethanes": 56.32907628451764,
      "Turbidity": 4.500656274942408
    }
  ]
}
```

**Response Model - BatchPredictionResponse:**
```json
{
  "total_samples": 2,
  "successful": 2,
  "failed": 0,
  "results": [
    {
      "index": 0,
      "success": true,
      "Potability": 0,
      "missing_fields_count": 0,
      "error_message": null
    },
    {
      "index": 1,
      "success": true,
      "Potability": 0,
      "missing_fields_count": 1,
      "error_message": null
    }
  ]
}
```

**Response Fields:**
- `total_samples`: Total number of samples in the request
- `successful`: Number of successfully processed samples
- `failed`: Number of samples that failed during processing
- `results`: Array of per-sample results

**Per-Sample Result Fields:**
- `index`: Index of the sample in the original request
- `success`: Whether the prediction succeeded
- `Potability`: Prediction result (0 or 1), `null` if failed
- `missing_fields_count`: Number of missing (null/NaN) fields in the input
- `error_message`: Error description if failed, `null` otherwise

**Important:** Each sample is processed using the same logic as the single `/predict` endpoint. Samples are processed in isolation - if a sample fails (due to unexpected errors), only that sample is marked as failed, while other samples continue to be processed.

**Example:**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{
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
        "Sulfate": null,
        "Conductivity": 592.8853591348523,
        "Organic_carbon": 15.180013116357259,
        "Trihalomethanes": 56.32907628451764,
        "Turbidity": 4.500656274942408
      }
    ]
  }'
```


## Test Scripts

### Single sample testing
Use [test_post_request.py](test_post_request.py) for testing the single `/predict` endpoint:
```bash
python3 test_post_request.py --url http://localhost:8000/predict --num-requests 5
```

### Batch testing with smoke test
Use [smoke_test_batch.py](smoke_test_batch.py) for comprehensive testing including batch endpoint:
```bash
# Local environment (port 8000)
python3 smoke_test_batch.py --base-url http://localhost:8000 --env local

# Container environment (port 5000)
python3 smoke_test_batch.py --base-url http://localhost:5000 --env container

# Print only example requests
python3 smoke_test_batch.py --examples-only

# Use custom test samples
python3 smoke_test_batch.py --samples-file my_samples.json
```

Environment variables:
- `WATER_POTABILITY_API_BASE_URL`: Default API base URL
- `WATER_POTABILITY_ENV`: Environment name (local/container)


## Docker deployment instructions on a local machine
* To build the container, run the following command
```
docker build -t fastapi_water_potability .
```
* To the run the container, run the following command
```
docker run -p 5000:5000 -t fastapi_water_potability
```
* Test the containerized API
```
python3 smoke_test_batch.py --base-url http://localhost:5000 --env container
```


## Kubernetes deployment instructions on a local machine
* To deploy the container on a kubernetes cluster, refer [kubernetes_deployment/README.md](kubernetes_deployment/README.md)


## HuggingFace deployment
* The FastAPI application with appropriate changes has also been deployed to [HuggingFace](https://huggingface.co/spaces/abhishekrs4/ML_water_potability)
* To test the deployed FastAPI app on HuggingFace, use the [test_post_request.py](https://huggingface.co/spaces/abhishekrs4/ML_water_potability/blob/main/test_post_request.py) script in the HuggingFace repo since the endpoint is different


## Documentation
The documentation generated with sphinx is available in [docs/_build/html/index.html](docs/_build/html/index.html)
