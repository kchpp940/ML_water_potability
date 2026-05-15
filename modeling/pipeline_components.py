import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, SimpleImputer, IterativeImputer
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    Normalizer,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
)
from sklearn.svm import SVC
import lightgbm as lgbm


def add_param_prefix(prefix, params):
    if params is None:
        return None
    return {f"{prefix}__{key}": value for key, value in params.items()}


class ComponentRegistry:
    IMPUTERS = {
        "simple": {
            "factory": lambda: SimpleImputer(),
            "param_space": {
                "strategy": ["mean", "median", "most_frequent"],
            },
        },
        "knn": {
            "factory": lambda: KNNImputer(),
            "param_space": {
                "n_neighbors": [5, 7],
                "weights": ["uniform", "distance"],
            },
        },
        "iterative": {
            "factory": lambda: IterativeImputer(),
            "param_space": {
                "initial_strategy": ["mean", "median", "most_frequent"],
                "imputation_order": ["ascending", "descending"],
            },
        },
    }

    PREPROCESSORS = {
        "std": {
            "factory": lambda: StandardScaler(),
            "param_space": None,
        },
        "min_max": {
            "factory": lambda: MinMaxScaler(feature_range=(1, 2), clip=True),
            "param_space": None,
        },
        "norm": {
            "factory": lambda: Normalizer(),
            "param_space": {
                "norm": ["l1", "l2", "max"],
            },
        },
        "poly": {
            "factory": lambda: PolynomialFeatures(),
            "param_space": {
                "degree": [2],
                "interaction_only": [True, False],
                "include_bias": [True, False],
            },
        },
        "robust": {
            "factory": lambda: RobustScaler(),
            "param_space": None,
        },
    }

    TRANSFORMERS = {
        "power_box_cox": {
            "factory": lambda: PowerTransformer(method="box-cox"),
            "param_space": None,
            "recommended_preprocessor": "min_max",
        },
        "power_yeo_johnson": {
            "factory": lambda: PowerTransformer(method="yeo-johnson"),
            "param_space": None,
            "recommended_preprocessor": "std",
        },
    }

    CLASSIFIERS = {
        "ada_boost": {
            "factory": lambda: AdaBoostClassifier(),
            "param_space": {
                "learning_rate": [0.5, 1, 1.5, 2, 2.5, 3],
                "n_estimators": [100, 200, 500],
            },
        },
        "log_reg": {
            "factory": lambda: LogisticRegression(max_iter=200, solver="saga"),
            "param_space": {
                "penalty": ["l1", "l2", "elasticnet"],
                "class_weight": [None, "balanced"],
                "C": [0.1, 0.5, 1, 2],
                "l1_ratio": np.arange(0.1, 1, 0.1),
            },
        },
        "random_forest": {
            "factory": lambda: RandomForestClassifier(),
            "param_space": {
                "n_estimators": [100, 250],
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 10, 25, 50, 75],
                "min_samples_leaf": [1, 5, 10, 20],
                "min_samples_split": [2, 3, 4, 5],
            },
        },
        "svc": {
            "factory": lambda: SVC(),
            "param_space": {
                "C": [0.5, 1, 1.5, 2, 2.5],
                "kernel": ["linear", "poly", "rbf", "sigmoid"],
                "degree": [2, 3, 4],
            },
        },
        "light_gbm": {
            "factory": lambda: lgbm.LGBMClassifier(
                boosting_type="gbdt", objective="binary", metric="auc", verbosity=-1
            ),
            "param_space": {
                "num_leaves": [15, 31, 63, 127, 255],
                "learning_rate": [0.1, 0.5, 1, 2],
                "n_estimators": [100, 500, 1000],
                "reg_lambda": [0.1, 0.5, 1],
                "min_data_in_leaf": [10, 20, 30, 50],
            },
        },
    }

    @classmethod
    def get_imputer(cls, imputer_type):
        if imputer_type not in cls.IMPUTERS:
            raise ValueError(f"Unknown imputer type: {imputer_type}")
        config = cls.IMPUTERS[imputer_type]
        return config["factory"](), config["param_space"]

    @classmethod
    def get_preprocessor(cls, preprocessor_type):
        if preprocessor_type not in cls.PREPROCESSORS:
            raise ValueError(f"Unknown preprocessor type: {preprocessor_type}")
        config = cls.PREPROCESSORS[preprocessor_type]
        return config["factory"](), config["param_space"]

    @classmethod
    def get_transformer(cls, transformer_type):
        if transformer_type not in cls.TRANSFORMERS:
            raise ValueError(f"Unknown transformer type: {transformer_type}")
        config = cls.TRANSFORMERS[transformer_type]
        return config["factory"](), config["param_space"], config.get("recommended_preprocessor")

    @classmethod
    def get_pca(cls, max_num_feats):
        return PCA(), {"n_components": np.arange(2, max_num_feats + 1)}

    @classmethod
    def get_classifier(cls, classifier_type):
        if classifier_type not in cls.CLASSIFIERS:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        config = cls.CLASSIFIERS[classifier_type]
        return config["factory"](), config["param_space"]
