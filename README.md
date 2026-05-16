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


## Docker deployment instructions on a local machine
* To build the container, run the following command
```
docker build -t fastapi_water_potability .
```
* To the run the container, run the following command
```
docker run -p 5000:5000 -t fastapi_water_potability
```


## Kubernetes deployment instructions on a local machine
* To deploy the container on a kubernetes cluster, refer [kubernetes_deployment/README.md](kubernetes_deployment/README.md)


## HuggingFace deployment
* The FastAPI application with appropriate changes has also been deployed to [HuggingFace](https://huggingface.co/spaces/abhishekrs4/ML_water_potability)
* To test the deployed FastAPI app on HuggingFace, use the [test_post_request.py](https://huggingface.co/spaces/abhishekrs4/ML_water_potability/blob/main/test_post_request.py) script in the HuggingFace repo since the endpoint is different


## Documentation
The documentation generated with sphinx is available in [docs/_build/html/index.html](docs/_build/html/index.html)


## Local Development & Troubleshooting

All default configurations (port, model paths, sample data) are centralized in [config.py](config.py).

### Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare model (skip if model_for_production/ already exists)
python get_model_for_production.py

# 3. Start server (validates model dir before launching)
python dev_server.py

# 4. Quick smoke test
python smoke_test.py

# 5. Batch testing (optional)
python test_post_request.py --num_requests 20
```

### Script Responsibilities
| Script | Purpose |
|--------|---------|
| [config.py](config.py) | Single source of truth for all defaults |
| [dev_server.py](dev_server.py) | Local dev entry: validate model dir + start uvicorn |
| [smoke_test.py](smoke_test.py) | Quick health check using default sample |
| [test_post_request.py](test_post_request.py) | Batch test with samples from dataset CSV |

### Troubleshooting
- If `dev_server.py` complains about missing model: run `python get_model_for_production.py`
- If `smoke_test.py` can't connect: verify server is running on port 5000
- Default port `5000` and paths are defined in [config.py](config.py)
