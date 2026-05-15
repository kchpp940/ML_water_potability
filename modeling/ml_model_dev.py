import os
import sys
import argparse

import mlflow
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_utils import WaterPotabilityDataLoader
from pipeline_components import ComponentRegistry, add_param_prefix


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
        imputer, params = ComponentRegistry.get_imputer(imputer_type)
        self._imputer = imputer
        self._imputer_params = add_param_prefix("imputer", params)

    def set_preprocessor(self, preprocessor_type):
        """
        ---------
        Arguments
        ---------
        preprocessor_type : str
            a string indicating the type of preprocessor to be used in the ML pipeline
        """
        preprocessor, params = ComponentRegistry.get_preprocessor(preprocessor_type)
        self._preprocessor = preprocessor
        self._preprocessor_params = add_param_prefix("preprocessor", params)

    def set_transformer(self, transformer_type):
        """
        ---------
        Arguments
        ---------
        transformer_type : str
            a string indicating the transformer type to be used in the ML pipeline
        
        Returns
        -------
        str or None
            recommended preprocessor type for this transformer, if any
        """
        transformer, params, recommended_preproc = ComponentRegistry.get_transformer(transformer_type)
        self._transformer = transformer
        return recommended_preproc

    def set_pca(self, max_num_feats):
        """
        ---------
        Arguments
        ---------
        max_num_feats : int
            an integer indicating the maximum number of features in the dataset
        """
        pca, params = ComponentRegistry.get_pca(max_num_feats)
        self._pca = pca
        self._pca_params = add_param_prefix("pca", params)

    def set_classifier(self, classifier_type):
        """
        ---------
        Arguments
        ---------
        classifier_type : str
            a string indicating the type of classifier to be used in the ML pipeline
        """
        classifier, params = ComponentRegistry.get_classifier(classifier_type)
        self._classifier = classifier
        self._classifier_params = add_param_prefix("classifier", params)

    def build_pipeline(self):
        steps = [("imputer", self._imputer)]
        params_list = [self._imputer_params]

        if self._preprocessor is not None:
            steps.append(("preprocessor", self._preprocessor))
            if self._preprocessor_params is not None:
                params_list.append(self._preprocessor_params)

        if self._transformer is not None:
            steps.append(("transformer", self._transformer))

        if self._pca is not None:
            steps.append(("pca", self._pca))
            params_list.append(self._pca_params)

        steps.append(("classifier", self._classifier))
        params_list.append(self._classifier_params)

        self.clf_pipeline = Pipeline(steps)
        self._set_pipeline_params(params_list)

    def _set_pipeline_params(self, list_pipeline_params):
        final_pipeline_params = {}
        for params in list_pipeline_params:
            if params is not None:
                final_pipeline_params.update(params)
        self.clf_pipeline_params = final_pipeline_params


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
        recommended_preproc = clf_pipeline.set_transformer(transformer_type)
        if preprocessor_type == "none" and recommended_preproc is not None:
            clf_pipeline.set_preprocessor(recommended_preproc)
            preprocessor_str = recommended_preproc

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
    with mlflow.start_run(experiment_id=experiment.experiment_id):
        # log the model and the metrics
        mlflow.sklearn.log_model(cv_best_estimator, model_log_str)
        mlflow.log_params(cv_best_params)
        mlflow.log_metric("cv_f1_score", cv_best_f1)
        mlflow.log_metric("train_f1_score", train_f1)
        mlflow.log_metric("train_acc_score", train_acc)
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_metric("test_acc_score", test_acc)
    # end mlflow logging
    mlflow.end_run()
    print(f"Completed mlflow logging for the best estimator")
    print("-" * 50)
    return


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
    init_and_train_model(ARGS)
    return


if __name__ == "__main__":
    main()
