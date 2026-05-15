# ML application for water potability classification


## Dataset Info
* The source of the dataset is the following [repo](https://github.com/MainakRepositor/Datasets/tree/master)
* The task is a binary classification task to predict the water potability given the different feature measurements of the water quality
* The dataset sample contains about 3.2K samples


## 本地快速检查

项目提供了一个开发者命令入口 `dev.py`，用于快速验证项目环境是否准备就绪：

```bash
# 一键健康检查（依赖 + 模型）
python dev.py doctor

# 只检查 Python 依赖
python dev.py check-deps

# 只检查模型目录
python dev.py check-model

# 显示 FastAPI 启动参数
python dev.py start-info

# 发送默认预测请求（需先启动服务）
python dev.py send-request

# 常见问题排查
python dev.py troubleshoot
```

查看所有可用命令：
```bash
python dev.py --help
```


## Repo Info
* This repo contains a water potability Machine Learning FastAPI application deployment
* For the MLOps, MLFlow has been utilized
* For deployment, an API has been developed and deployed using FastAPI and docker
* For the training, the dataset is split into 90% - 10% for train and test sets respectively
* For getting the latest model from the mlflow logs for production, use the script [get_model_for_production.py](get_model_for_production.py)
* The python packages are listed in [requirements.txt](requirements.txt)
* The docker container can be deployed using [Dockerfile](Dockerfile)
* For training and logging the model, use the [modeling/ml_model_dev.py](modeling/ml_model_dev.py)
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
