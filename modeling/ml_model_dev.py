import os
import sys
import joblib
import argparse
import collections

import mlflow
import numpy as np

import lightgbm as lgbm

from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.experimental import enable_iterative_imputer
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.impute import KNNImputer, SimpleImputer, IterativeImputer
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import (
    cross_validate,
    GridSearchCV,
    KFold,
)
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    Normalizer,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
)

from data_utils import WaterPotabilityDataLoader


def load_mlflow_model(dir_mlflow_model):
    """
    ---------
    Arguments
    ---------
    dir_mlflow_model : str
        full direcotry path of the mlflow model

    -------
    Returns
    -------
    model_pipeline : object
        an object of the mlflow sklearn model pipeline
    """
    model_pipeline = mlflow.sklearn.load_model(dir_mlflow_model)
    return model_pipeline


class ClassificationPipeline:
    def __init__(self):
        self._imputer = None
        self._imputer_params = None
        self._preprocessor = None
        self._preprocessor_params = None
        self._transformer = None
        self._pca = None
        self._pca_params = None
        self._classifier = None
        self._classifier_params = None

        self.clf_pipeline = None
        self.clf_pipeline_params = None

    def set_imputer(self, imputer_type):
        """
        ---------
        Arguments
        ---------
        imputer_type : str
            a string indicating the type of imputer to be used in the ML pipeline
        """

        # setup parameter search space for different imputers
        imputer, imputer_params = None, None
        if imputer_type == "simple":
            imputer = SimpleImputer()
            imputer_params = {
                "imputer__strategy": ["mean", "median", "most_frequent"],
            }
        elif imputer_type == "knn":
            imputer = KNNImputer()
            imputer_params = {
                "imputer__n_neighbors": [5, 7],
                "imputer__weights": ["uniform", "distance"],
            }
        elif imputer_type == "iterative":
            imputer = IterativeImputer()
            imputer_params = {
                "imputer__initial_strategy": ["mean", "median", "most_frequent"],
                "imputer__imputation_order": ["ascending", "descending"],
            }
        else:
            print(f"unidentified option for arg, imputer_type: {imputer_type}")
            sys.exit(0)

        self._imputer = imputer
        self._imputer_params = imputer_params
        return

    def set_preprocessor(self, preprocessor_type):
        """
        ---------
        Arguments
        ---------
        preprocessor_type : str
            a string indicating the type of preprocessor to be used in the ML pipeline
        """
        if preprocessor_type == "std":
            preprocessor = StandardScaler()
            preprocessor_params = None
        elif preprocessor_type == "min_max":
            # range must be positive for box-cox transformation
            # so use min max scaler and make sure range is proper
            # so use the same range even without that transformation
            preprocessor = MinMaxScaler(feature_range=(1, 2), clip=True)
            preprocessor_params = None
        elif preprocessor_type == "norm":
            preprocessor = Normalizer()
            preprocessor_params = {
                "preprocessing__norm": ["l1", "l2", "max"],
            }
        elif preprocessor_type == "poly":
            preprocessor = PolynomialFeatures()
            preprocessor_params = {
                "preprocessor__degree": [2],
                "preprocessor__interaction_only": [True, False],
                "preprocessor__include_bias": [True, False],
            }
        elif preprocessor_type == "robust":
            preprocessor = RobustScaler()
            preprocessor_params = None
        else:
            print(
                f"unidentified option for arg, preprocessor_type: {preprocessor_type}"
            )
            sys.exit(0)

        self._preprocessor = preprocessor
        self._preprocessor_params = preprocessor_params
        return

    def set_transformer(self, transformer_type):
        """
        ---------
        Arguments
        ---------
        transformer_type : str
            a string indicating the transformer type to be used in the ML pipeline
        """
        if transformer_type == "power_box_cox":
            self._transformer = PowerTransformer(method="box-cox")
        elif transformer_type == "power_yeo_johnson":
            self._transformer = PowerTransformer(method="yeo-johnson")
        else:
            print(f"unidentified option for arg, transformer_type: {transformer_type}")
            sys.exit(0)
        return

    def set_pca(self, max_num_feats):
        """
        ---------
        Arguments
        ---------
        max_num_feats : int
            an integer indicating the maximum number of features in the dataset
        """
        self._pca = PCA()
        self._pca_params = {
            "pca__n_components": np.arange(2, max_num_feats + 1),
        }
        return

    def set_classifier(self, classifier_type):
        """
        ---------
        Arguments
        ---------
        classifier_type : str
            a string indicating the type of classifier to be used in the ML pipeline
        """

        # setup parameter search space for different classifiers
        classifier, classifier_params = None, None
        if classifier_type == "ada_boost":
            classifier = AdaBoostClassifier()
            classifier_params = {
                "classifier__learning_rate": [0.5, 1, 1.5, 2, 2.5, 3],
                "classifier__n_estimators": [100, 200, 500],
            }
        elif classifier_type == "log_reg":
            classifier = LogisticRegression(max_iter=200, solver="saga")
            classifier_params = {
                "classifier__penalty": ["l1", "l2", "elasticnet"],
                "classifier__class_weight": [None, "balanced"],
                "classifier__C": [0.1, 0.5, 1, 2],
                "classifier__l1_ratio": np.arange(0.1, 1, 0.1),
            }
        elif classifier_type == "random_forest":
            classifier = RandomForestClassifier()
            classifier_params = {
                "classifier__n_estimators": [100, 250],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_depth": [None, 10, 25, 50, 75],
                "classifier__min_samples_leaf": [1, 5, 10, 20],
                "classifier__min_samples_split": [2, 3, 4, 5],
            }
        elif classifier_type == "svc":
            classifier = SVC()
            classifier_params = {
                "classifier__C": [0.5, 1, 1.5, 2, 2.5],
                "classifier__kernel": ["linear", "poly", "rbf", "sigmoid"],
                "classifier__degree": [2, 3, 4],
            }
        elif classifier_type == "light_gbm":
            classifier = lgbm.LGBMClassifier(
                boosting_type="gbdt", objective="binary", metric="auc", verbosity=-1
            )
            classifier_params = {
                "classifier__num_leaves": [15, 31, 63, 127, 255],
                "classifier__learning_rate": [0.1, 0.5, 1, 2],
                "classifier__n_estimators": [100, 500, 1000],
                "classifier__reg_lambda": [0.1, 0.5, 1],
                "classifier__min_data_in_leaf": [10, 20, 30, 50],
            }
        else:
            print(f"unidentified option for arg, classifier_type: {classifier_type}")
            sys.exit(0)

        self._classifier = classifier
        self._classifier_params = classifier_params
        return

    def build_pipeline(self):
        if self._pca == None:
            if self._preprocessor == None:
                self.clf_pipeline = Pipeline(
                    [("imputer", self._imputer), ("classifier", self._classifier)]
                )
                list_pipeline_params = [self._imputer_params, self._classifier_params]
            else:
                if self._transformer == None:
                    self.clf_pipeline = Pipeline(
                        [
                            ("imputer", self._imputer),
                            ("preprocessor", self._preprocessor),
                            ("classifier", self._classifier),
                        ]
                    )
                else:
                    self.clf_pipeline = Pipeline(
                        [
                            ("imputer", self._imputer),
                            ("preprocessor", self._preprocessor),
                            ("transformer", self._transformer),
                            ("classifier", self._classifier),
                        ]
                    )
                if self._preprocessor_params is not None:
                    list_pipeline_params = [
                        self._imputer_params,
                        self._preprocessor_params,
                        self._classifier_params,
                    ]
                else:
                    list_pipeline_params = [
                        self._imputer_params,
                        self._classifier_params,
                    ]
        else:
            # Preprocessing is a must for applying PCA
            self.clf_pipeline = Pipeline(
                [
                    ("imputer", self._imputer),
                    ("preprocessor", self._preprocessor),
                    ("pca", self._pca),
                    ("classifier", self._classifier),
                ]
            )
            if self._preprocessor_params is not None:
                list_pipeline_params = [
                    self._imputer_params,
                    self._preprocessor_params,
                    self._pca_params,
                    self._classifier_params,
                ]
            else:
                list_pipeline_params = [
                    self._imputer_params,
                    self._pca_params,
                    self._classifier_params,
                ]
        self._set_pipeline_params(list_pipeline_params)
        return

    def _set_pipeline_params(self, list_pipeline_params):
        """
        ---------
        Arguments
        ---------
        list_pipeline_params : list
            a list of dictionaries of pipeline params
        """
        final_pipeline_params = {}
        for _index in range(len(list_pipeline_params)):
            temp_pipeline_params = {
                **final_pipeline_params,
                **list_pipeline_params[_index],
            }
            final_pipeline_params = temp_pipeline_params
        self.clf_pipeline_params = final_pipeline_params
        return


def train_model(
    water_pot_dataset,
    imputer_type,
    preprocessor_type,
    transformer_type,
    classifier_type,
    is_pca=False,
):
    """
    ---------
    Arguments
    ---------
    water_pot_dataset : object
        an object of type WaterPotabilityDataLoader class
    imputer_type : str
        a string indicating the imputer type to be used in the ML pipeline
    preprocessor_type : str
        a string indicating the preprocessor type to be used in the ML pipeline
    transformer_type : str
        a string indicating the additional transformer type to be used in the ML pipeline
    classifier_type : str
        a string indicating the classifier type to be used in the ML pipeline
    is_pca : bool
        a boolean indicating whether to use PCA or not in the ML pipeline
    """
    # get data arrays from the data frame for train and test sets
    X_train, Y_train = water_pot_dataset.get_data_from_data_frame(which_set="train")
    X_test, Y_test = water_pot_dataset.get_data_from_data_frame(which_set="test")

    pca_str = "no_pca"
    preprocessor_str = "no_preproc"
    transformer_str = "no_transform"

    clf_pipeline = ClassificationPipeline()

    # set imputer and its params
    clf_pipeline.set_imputer(imputer_type)

    # set preprocessor and its params
    if preprocessor_type != "none":
        clf_pipeline.set_preprocessor(preprocessor_type)
        preprocessor_str = preprocessor_type

    # set the additional transformer if needed
    if transformer_type != "none":
        transformer_str = transformer_type
        if transformer_type == "power_box_cox":
            # range must be positive for box-cox transformation
            # so use min max scaler and make sure range is proper
            clf_pipeline.set_preprocessor("min_max")
            clf_pipeline.set_transformer(transformer_type)
            preprocessor_str = "min_max"
        else:
            # std scaler for yeo-johnson transformation yields better results
            clf_pipeline.set_preprocessor("std")
            clf_pipeline.set_transformer(transformer_type)
            preprocessor_str = "std"

    # to use PCA or not
    if is_pca == True:
        clf_pipeline.set_pca(X_train.shape[1])
        pca_str = "pca"

    # set classifier and its params
    clf_pipeline.set_classifier(classifier_type)

    print("\n" + "-" * 100)
    # build the model pipeline
    clf_pipeline.build_pipeline()
    print(clf_pipeline.clf_pipeline)

    print("\n" + "-" * 100)
    print("Model pipeline params space: ")
    print(clf_pipeline.clf_pipeline_params)
    print("-" * 100)

    # setup grid search with k-fold cross validation
    k_fold_cv = KFold(n_splits=5, shuffle=True, random_state=4)
    grid_cv = GridSearchCV(
        clf_pipeline.clf_pipeline,
        clf_pipeline.clf_pipeline_params,
        scoring="f1",
        cv=k_fold_cv,
    )
    grid_cv.fit(X_train, Y_train)

    # get the cross validation score and the params for the best estimator
    cv_best_estimator = grid_cv.best_estimator_
    cv_best_f1 = grid_cv.best_score_
    cv_best_params = grid_cv.best_params_

    # predict and compute train set metrics
    Y_train_pred = cv_best_estimator.predict(X_train)
    train_f1 = f1_score(Y_train, Y_train_pred)
    train_acc = accuracy_score(Y_train, Y_train_pred)

    # predict and compute test set metrics
    Y_test_pred = cv_best_estimator.predict(X_test)
    test_f1 = f1_score(Y_test, Y_test_pred)
    test_acc = accuracy_score(Y_test, Y_test_pred)

    print("\n" + "-" * 50)
    # begin mlflow logging for the best estimator
    mlflow.set_experiment("water_potability")
    experiment = mlflow.get_experiment_by_name("water_potability")
    print(f"Started mlflow logging for the best estimator")
    model_log_str = f"{imputer_type}_{preprocessor_str}_{transformer_str}_{pca_str}_{classifier_type}"

    run_id = None
    with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
        run_id = run.info.run_id
        mlflow.sklearn.log_model(cv_best_estimator, model_log_str)
        mlflow.log_params(cv_best_params)
        mlflow.log_metric("cv_f1_score", cv_best_f1)
        mlflow.log_metric("train_f1_score", train_f1)
        mlflow.log_metric("train_acc_score", train_acc)
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_metric("test_acc_score", test_acc)
        mlflow.set_tag("imputer", imputer_type)
        mlflow.set_tag("preprocessor", preprocessor_type)
        mlflow.set_tag("transformer", transformer_type)
        mlflow.set_tag("pca", pca_str)
        mlflow.set_tag("classifier", classifier_type)
        mlflow.set_tag("model_combination", model_log_str)
    # end mlflow logging
    mlflow.end_run()
    print(f"Completed mlflow logging for the best estimator, Run ID: {run_id}")
    print("-" * 50)

    result = {
        "combination": {
            "imputer": imputer_type,
            "preprocessor": preprocessor_type,
            "transformer": transformer_type,
            "pca": is_pca,
            "classifier": classifier_type,
        },
        "best_params": cv_best_params,
        "metrics": {
            "cv_f1_score": cv_best_f1,
            "train_f1_score": train_f1,
            "train_acc_score": train_acc,
            "test_f1_score": test_f1,
            "test_acc_score": test_acc,
        },
        "mlflow": {
            "experiment_name": "water_potability",
            "experiment_id": experiment.experiment_id,
            "run_id": run_id,
            "model_name": model_log_str,
        },
        "cross_validation": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": 4,
            "scoring": "f1",
        },
    }
    return result


def init_and_train_model(ARGS):
    water_pot_dataset = WaterPotabilityDataLoader(ARGS.file_csv)
    water_pot_dataset.read_csv_file()
    water_pot_dataset.split_data()

    num_samples_train = water_pot_dataset.df_train.shape[0]
    num_samples_test = water_pot_dataset.df_test.shape[0]

    print("\n" + "-" * 40)
    print("Num samples after splitting the dataset")
    print("-" * 40)
    print(f"train: {num_samples_train}, test: {num_samples_test}")

    print("\n" + "-" * 40)
    print("A few samples from train data")
    print("-" * 40)
    print(water_pot_dataset.df_train.head())

    if ARGS.is_train:
        train_model(
            water_pot_dataset,
            ARGS.imputer_type,
            ARGS.preprocessor_type,
            ARGS.transformer_type,
            ARGS.classifier_type,
            bool(ARGS.is_pca),
        )
    return


# ==========================================================================
# 新增：配置驱动的批量训练功能
# ==========================================================================

import json
import yaml
from datetime import datetime


def load_training_config(config_path="training_config.yaml"):
    """
    加载训练配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def get_enabled_components(config, component_type):
    """
    从配置中获取启用的组件列表

    Args:
        config: 配置字典
        component_type: 组件类型 (imputers, preprocessors, transformers, classifiers)

    Returns:
        启用的组件名称列表
    """
    available = config.get(component_type, {}).get("available", {})
    enabled_list = config.get(component_type, {}).get("enabled", [])
    if not enabled_list:
        enabled_list = [name for name, cfg in available.items() if cfg.get("enabled", False)]
    return enabled_list


def generate_combinations(config):
    """
    根据配置生成所有有效的训练组合

    Args:
        config: 配置字典

    Returns:
        组合列表，每个组合是一个字典，包含训练参数
    """
    imputers = get_enabled_components(config, "imputers")
    preprocessors = get_enabled_components(config, "preprocessors")
    transformers = get_enabled_components(config, "transformers")
    classifiers = get_enabled_components(config, "classifiers")
    pca_options = [False]
    if config.get("pca", {}).get("enabled", False):
        pca_options.append(True)

    combinations = []
    for imputer in imputers:
        for preprocessor in preprocessors:
            for transformer in transformers:
                for classifier in classifiers:
                    for is_pca in pca_options:
                        if is_pca and preprocessor == "none":
                            continue
                        if transformer != "none" and preprocessor != "none":
                            continue
                        combinations.append({
                            "imputer_type": imputer,
                            "preprocessor_type": preprocessor,
                            "transformer_type": transformer,
                            "classifier_type": classifier,
                            "is_pca": is_pca,
                        })
    return combinations


def save_training_summary(results, failed_results, config_path, output_path="training_summary.json"):
    """
    保存训练摘要到 JSON 文件

    Args:
        results: 成功的训练结果列表
        failed_results: 失败的训练结果列表
        config_path: 配置文件路径
        output_path: 输出文件路径

    Returns:
        摘要字典
    """
    config = load_training_config(config_path)

    enabled_components = {
        "imputers": get_enabled_components(config, "imputers"),
        "preprocessors": get_enabled_components(config, "preprocessors"),
        "transformers": get_enabled_components(config, "transformers"),
        "classifiers": get_enabled_components(config, "classifiers"),
        "pca_enabled": config.get("pca", {}).get("enabled", False),
    }

    best_result = None
    if results:
        best_result = max(results, key=lambda x: x["metrics"]["test_f1_score"])

    success_count = len(results)
    failed_count = len(failed_results)
    total_count = success_count + failed_count

    summary = {
        "timestamp": datetime.now().isoformat(),
        "config_file": config_path,
        "enabled_components": enabled_components,
        "cross_validation": config.get("cross_validation", {}),
        "data_config": config.get("data", {}),
        "total_combinations": total_count,
        "success_count": success_count,
        "failed_count": failed_count,
        "results": results,
        "failed_results": failed_results,
        "best_model": best_result,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nTraining summary saved to: {output_path}")
    print(f"Total: {total_count}, Success: {success_count}, Failed: {failed_count}")
    if best_result:
        print(f"\nBest Model Summary:")
        print(f"  Combination: {best_result['combination']}")
        print(f"  Test F1 Score: {best_result['metrics']['test_f1_score']:.4f}")
        print(f"  Test Accuracy: {best_result['metrics']['test_acc_score']:.4f}")
        print(f"  MLflow Run ID: {best_result['mlflow']['run_id']}")
        print(f"  Model Save Path: {best_result['mlflow']['artifact_uri']}")

    return summary


def build_params_from_config(config, component_type, component_name, prefix):
    """
    从配置中读取组件的参数空间，转换为 GridSearchCV 所需的格式

    Args:
        config: 配置字典
        component_type: 组件类型 (imputers, preprocessors, classifiers)
        component_name: 组件名称 (如 "knn", "log_reg")
        prefix: 参数前缀 (如 "imputer__", "classifier__")

    Returns:
        参数字典，如果配置中没有 params 则返回 None
    """
    component_config = config.get(component_type, {}).get("available", {}).get(component_name, {})
    params = component_config.get("params")
    if params is None:
        return None
    return {f"{prefix}{k}": v for k, v in params.items()}


def override_pipeline_params(clf_pipeline, config, imputer_type, preprocessor_type, classifier_type, is_pca, X_train_shape):
    """
    用配置文件中的参数空间覆盖 pipeline 的默认参数

    Args:
        clf_pipeline: ClassificationPipeline 实例（已 build_pipeline）
        config: 配置字典
        imputer_type: 填补器类型
        preprocessor_type: 预处理器类型
        classifier_type: 分类器类型
        is_pca: 是否启用 PCA
        X_train_shape: 训练数据特征数
    """
    overridden_params = {}

    imputer_params = build_params_from_config(config, "imputers", imputer_type, "imputer__")
    if imputer_params:
        overridden_params.update(imputer_params)

    if preprocessor_type != "none":
        preproc_params = build_params_from_config(config, "preprocessors", preprocessor_type, "preprocessor__")
        if preproc_params:
            overridden_params.update(preproc_params)

    if is_pca:
        n_components_range = config.get("pca", {}).get("n_components_range")
        if n_components_range:
            start, end = n_components_range
            overridden_params["pca__n_components"] = np.arange(start, min(end, X_train_shape) + 1)

    classifier_params = build_params_from_config(config, "classifiers", classifier_type, "classifier__")
    if classifier_params:
        overridden_params.update(classifier_params)

    if overridden_params:
        clf_pipeline.clf_pipeline_params.update(overridden_params)

    return clf_pipeline.clf_pipeline_params


def train_model_with_config(
    water_pot_dataset,
    imputer_type,
    preprocessor_type,
    transformer_type,
    classifier_type,
    is_pca,
    config,
):
    """
    配置驱动的训练函数 - 共用原始 ClassificationPipeline
    所有参数空间、CV 参数从配置文件读取，覆盖默认值
    """
    X_train, Y_train = water_pot_dataset.get_data_from_data_frame(which_set="train")
    X_test, Y_test = water_pot_dataset.get_data_from_data_frame(which_set="test")

    pca_str = "no_pca"
    preprocessor_str = "no_preproc"
    transformer_str = "no_transform"

    clf_pipeline = ClassificationPipeline()

    clf_pipeline.set_imputer(imputer_type)

    if preprocessor_type != "none":
        clf_pipeline.set_preprocessor(preprocessor_type)
        preprocessor_str = preprocessor_type

    if transformer_type != "none":
        transformer_str = transformer_type
        if transformer_type == "power_box_cox":
            clf_pipeline.set_preprocessor("min_max")
            clf_pipeline.set_transformer(transformer_type)
            preprocessor_str = "min_max"
        else:
            clf_pipeline.set_preprocessor("std")
            clf_pipeline.set_transformer(transformer_type)
            preprocessor_str = "std"

    if is_pca:
        clf_pipeline.set_pca(X_train.shape[1])
        pca_str = "pca"

    clf_pipeline.set_classifier(classifier_type)

    print("\n" + "-" * 100)
    print(f"Training (config-driven): {imputer_type} | {preprocessor_type} | {transformer_type} | {pca_str} | {classifier_type}")
    print("-" * 100)
    clf_pipeline.build_pipeline()
    print(clf_pipeline.clf_pipeline)

    override_pipeline_params(
        clf_pipeline, config, imputer_type, preprocessor_type, classifier_type, is_pca, X_train.shape[1]
    )

    print("\n" + "-" * 100)
    print("Model pipeline params space (overridden by config): ")
    for k, v in clf_pipeline.clf_pipeline_params.items():
        print(f"  {k}: {v}")
    print("-" * 100)

    cv_config = config.get("cross_validation", {})
    n_splits = cv_config.get("n_splits", 5)
    shuffle = cv_config.get("shuffle", True)
    random_state = cv_config.get("random_state", 4)
    scoring = cv_config.get("scoring", "f1")

    print(f"Cross validation config (from config): n_splits={n_splits}, shuffle={shuffle}, random_state={random_state}, scoring={scoring}")

    k_fold_cv = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    grid_cv = GridSearchCV(
        clf_pipeline.clf_pipeline,
        clf_pipeline.clf_pipeline_params,
        scoring=scoring,
        cv=k_fold_cv,
    )
    grid_cv.fit(X_train, Y_train)

    cv_best_estimator = grid_cv.best_estimator_
    cv_best_f1 = grid_cv.best_score_
    cv_best_params = grid_cv.best_params_

    Y_train_pred = cv_best_estimator.predict(X_train)
    train_f1 = f1_score(Y_train, Y_train_pred)
    train_acc = accuracy_score(Y_train, Y_train_pred)

    Y_test_pred = cv_best_estimator.predict(X_test)
    test_f1 = f1_score(Y_test, Y_test_pred)
    test_acc = accuracy_score(Y_test, Y_test_pred)

    print("\n" + "-" * 50)
    print(f"Best CV F1: {cv_best_f1:.4f}")
    print(f"Test F1: {test_f1:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print("-" * 50)

    experiment_name = config.get("output", {}).get("mlflow_experiment", "water_potability")
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    print(f"Started mlflow logging for the best estimator")
    model_log_str = f"{imputer_type}_{preprocessor_str}_{transformer_str}_{pca_str}_{classifier_type}"

    run_id = None
    artifact_uri = None
    with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
        run_id = run.info.run_id
        artifact_uri = run.info.artifact_uri
        mlflow.sklearn.log_model(cv_best_estimator, model_log_str)
        mlflow.log_params(cv_best_params)
        mlflow.log_metric("cv_f1_score", cv_best_f1)
        mlflow.log_metric("train_f1_score", train_f1)
        mlflow.log_metric("train_acc_score", train_acc)
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_metric("test_acc_score", test_acc)
        mlflow.set_tag("imputer", imputer_type)
        mlflow.set_tag("preprocessor", preprocessor_type)
        mlflow.set_tag("transformer", transformer_type)
        mlflow.set_tag("pca", pca_str)
        mlflow.set_tag("classifier", classifier_type)
        mlflow.set_tag("model_combination", model_log_str)
        mlflow.set_tag("config_driven", "true")

    mlflow.end_run()
    print(f"Completed mlflow logging for the best estimator, Run ID: {run_id}")
    print(f"Model artifact URI: {artifact_uri}")
    print("-" * 50)

    result = {
        "combination": {
            "imputer": imputer_type,
            "preprocessor": preprocessor_type,
            "transformer": transformer_type,
            "pca": is_pca,
            "classifier": classifier_type,
        },
        "config_params": {
            "imputer_params": build_params_from_config(config, "imputers", imputer_type, ""),
            "preprocessor_params": build_params_from_config(config, "preprocessors", preprocessor_type, ""),
            "classifier_params": build_params_from_config(config, "classifiers", classifier_type, ""),
        },
        "best_params": cv_best_params,
        "metrics": {
            "cv_f1_score": cv_best_f1,
            "train_f1_score": train_f1,
            "train_acc_score": train_acc,
            "test_f1_score": test_f1,
            "test_acc_score": test_acc,
        },
        "mlflow": {
            "experiment_name": experiment_name,
            "experiment_id": experiment.experiment_id,
            "run_id": run_id,
            "model_name": model_log_str,
            "artifact_uri": artifact_uri,
            "model_path": f"{artifact_uri}/{model_log_str}",
        },
        "cross_validation": {
            "n_splits": n_splits,
            "shuffle": shuffle,
            "random_state": random_state,
            "scoring": scoring,
        },
        "status": "success",
        "config_file_params_used": True,
    }
    return result


def batch_train_from_config(config_path):
    """
    从配置文件批量训练所有组合

    Args:
        config_path: 配置文件路径
    """
    config = load_training_config(config_path)

    file_csv = config.get("data", {}).get("file_csv", "dataset/water_potability.csv")

    water_pot_dataset = WaterPotabilityDataLoader(file_csv)
    water_pot_dataset.read_csv_file()
    water_pot_dataset.split_data()

    num_samples_train = water_pot_dataset.df_train.shape[0]
    num_samples_test = water_pot_dataset.df_test.shape[0]

    print("\n" + "-" * 40)
    print("Num samples after splitting the dataset")
    print("-" * 40)
    print(f"train: {num_samples_train}, test: {num_samples_test}")

    print("\n" + "-" * 40)
    print("A few samples from train data")
    print("-" * 40)
    print(water_pot_dataset.df_train.head())

    combinations = generate_combinations(config)
    print(f"\n" + "=" * 60)
    print(f"Generated {len(combinations)} training combinations from config")
    print("=" * 60)

    results = []
    failed_results = []
    for i, combo in enumerate(combinations, 1):
        print(f"\n{'=' * 60}")
        print(f"Training combination {i}/{len(combinations)}")
        print(f"{'=' * 60}")
        try:
            result = train_model_with_config(
                water_pot_dataset,
                combo["imputer_type"],
                combo["preprocessor_type"],
                combo["transformer_type"],
                combo["classifier_type"],
                combo["is_pca"],
                config,
            )
            results.append(result)
        except Exception as e:
            error_msg = str(e)
            import traceback
            traceback_str = traceback.format_exc()
            print(f"Error training combination {combo}: {error_msg}")
            failed_result = {
                "combination": {
                    "imputer": combo["imputer_type"],
                    "preprocessor": combo["preprocessor_type"],
                    "transformer": combo["transformer_type"],
                    "pca": combo["is_pca"],
                    "classifier": combo["classifier_type"],
                },
                "status": "failed",
                "error": error_msg,
                "traceback": traceback_str,
            }
            failed_results.append(failed_result)
            continue

    output_file = config.get("output", {}).get("summary_file", "training_summary.json")
    save_training_summary(results, failed_results, config_path, output_file)


def main():
    file_csv = "dataset/water_potability.csv"
    classifier_type = "ada_boost"
    imputer_type = "knn"
    preprocessor_type = "none"
    transformer_type = "none"
    is_train = 1
    is_pca = 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--config",
        default=None,
        type=str,
        help="path to training configuration YAML file (enables batch training mode)",
    )
    parser.add_argument(
        "--file_csv", default=file_csv, type=str, help="full path to dataset csv file"
    )
    parser.add_argument(
        "--is_train", default=is_train, type=int, choices=[0, 1], help="to train or not"
    )
    parser.add_argument(
        "--classifier_type",
        default=classifier_type,
        type=str,
        choices=["ada_boost", "log_reg", "random_forest", "svc", "light_gbm"],
        help="classifier to be used in the ML model pipeline",
    )
    parser.add_argument(
        "--imputer_type",
        default=imputer_type,
        type=str,
        choices=["simple", "knn", "iterative"],
        help="imputer to be used in the ML model pipeline",
    )
    parser.add_argument(
        "--preprocessor_type",
        default=preprocessor_type,
        type=str,
        choices=["none", "std", "min_max", "norm", "poly", "robust"],
        help="preprocessor to be used in the ML model pipeline",
    )
    parser.add_argument(
        "--transformer_type",
        default=transformer_type,
        type=str,
        choices=["none", "power_box_cox", "power_yeo_johnson"],
        help="additional transformer to be used in the ML model pipeline",
    )
    parser.add_argument(
        "--is_pca",
        default=is_pca,
        type=int,
        choices=[0, 1],
        help="indicates if pca should be used in the ML model pipeline (0: False, 1: True)",
    )

    ARGS, unparsed = parser.parse_known_args()

    if ARGS.is_train:
        if ARGS.config:
            batch_train_from_config(ARGS.config)
        else:
            init_and_train_model(ARGS)
    return


if __name__ == "__main__":
    main()
