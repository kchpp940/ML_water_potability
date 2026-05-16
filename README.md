# ML application for water potability classification


## 🚀 Quick Start for Developers

Use the unified developer entry script to set up and verify your environment:

```bash
# Install dependencies first
pip install -r requirements.txt

# Step 1: Check environment
#   Hard checks (must pass): Python dependencies, model directory, dataset
#   Port status (informational only, not an error):
#     - Port available → ready to start
#     - Port occupied → service may already be running, skip to test
python dev_entry.py check

# Step 2: Show start commands (local + Docker)
python dev_entry.py start

# Step 3: Copy and run the printed start command, e.g.:
uvicorn app:app --host 0.0.0.0 --port 5000 --reload

# Step 4: Run smoke tests via test_post_request.py (server must be running)
python dev_entry.py test

# Other useful commands:
python dev_entry.py config         # View current configuration
python dev_entry.py troubleshoot # Show troubleshooting guide
```

After successful startup, access:
- API endpoint: http://0.0.0.0:5000
- Interactive docs: http://0.0.0.0:5000/docs

Note: dev_entry.py is a thin wrapper that only checks, prompts, and delegates.
It does NOT manage the server lifecycle - run the printed commands directly.
Port being occupied is not an error — it may mean your service is already running.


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
* Unified developer entry point: [dev_entry.py](dev_entry.py)
* Centralized configuration: [config.py](config.py)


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
