import argparse
import sys

import mlflow
import numpy as np
from sklearn.metrics import classification_report

from data_utils import WaterPotabilityDataLoader
from ml_model_dev import ClassificationPipeline, load_mlflow_model


def validate_pipeline_param_prefixes():
    """
    Regression test: Validate that all parameter prefixes match pipeline step names.
    Covers common combinations: imputer variants, norm, poly, pca, transformers, classifiers.
    """
    print("="*70)
    print("Running Pipeline Parameter Prefix Validation (Regression Guard)")
    print("="*70)
    
    test_configs = [
        {
            "name": "SimpleImputer + StandardScaler + LogisticRegression",
            "imputer": "simple",
            "preprocessor": "std",
            "transformer": None,
            "classifier": "log_reg",
            "pca": False,
        },
        {
            "name": "KNNImputer + Normalizer + AdaBoost",
            "imputer": "knn",
            "preprocessor": "norm",
            "transformer": None,
            "classifier": "ada_boost",
            "pca": False,
        },
        {
            "name": "IterativeImputer + PolynomialFeatures + RandomForest",
            "imputer": "iterative",
            "preprocessor": "poly",
            "transformer": None,
            "classifier": "random_forest",
            "pca": False,
        },
        {
            "name": "SimpleImputer + StandardScaler + PCA + SVC",
            "imputer": "simple",
            "preprocessor": "std",
            "transformer": None,
            "classifier": "svc",
            "pca": True,
            "pca_feats": 10,
        },
        {
            "name": "SimpleImputer + PolynomialFeatures + PCA + LogisticRegression",
            "imputer": "simple",
            "preprocessor": "poly",
            "transformer": None,
            "classifier": "log_reg",
            "pca": True,
            "pca_feats": 10,
        },
        {
            "name": "SimpleImputer + MinMaxScaler + PowerTransformer(box-cox) + LightGBM",
            "imputer": "simple",
            "preprocessor": "min_max",
            "transformer": "power_box_cox",
            "classifier": "light_gbm",
            "pca": False,
        },
        {
            "name": "KNNImputer + StandardScaler + PowerTransformer(yeo-johnson) + RandomForest",
            "imputer": "knn",
            "preprocessor": "std",
            "transformer": "power_yeo_johnson",
            "classifier": "random_forest",
            "pca": False,
        },
    ]
    
    all_passed = True
    for config in test_configs:
        print(f"\n[{config['name']}]")
        try:
            pipeline = ClassificationPipeline()
            pipeline.set_imputer(config["imputer"])
            
            if config["preprocessor"]:
                pipeline.set_preprocessor(config["preprocessor"])
            
            if config["transformer"]:
                pipeline.set_transformer(config["transformer"])
            
            if config["pca"]:
                pipeline.set_pca(config.get("pca_feats", 10))
            
            pipeline.set_classifier(config["classifier"])
            pipeline.build_pipeline()
            
            step_names = [name for name, _ in pipeline.clf_pipeline.steps]
            param_keys = list(pipeline.clf_pipeline_params.keys())
            print(f"  Steps: {step_names}")
            print(f"  Params: {param_keys[:5]}{'...' if len(param_keys) > 5 else ''}")
            print(f"  ✓ Validation passed")
            
        except ValueError as e:
            print(f"  ✗ FAILED: {e}")
            all_passed = False
        except Exception as e:
            print(f"  ✗ ERROR: {type(e).__name__}: {e}")
            all_passed = False
    
    print("\n" + "="*70)
    if all_passed:
        print("ALL PIPELINE PARAMETER PREFIX VALIDATIONS PASSED!")
        print("="*70)
        return True
    else:
        print("SOME VALIDATIONS FAILED!")
        print("="*70)
        return False


def test_ml_pipeline(ARGS):
    water_pot_dataset = WaterPotabilityDataLoader(ARGS.file_csv)
    water_pot_dataset.read_csv_file()
    water_pot_dataset.split_data()
    X_test, Y_test = water_pot_dataset.get_data_from_data_frame(which_set="test")

    model_pipeline = load_mlflow_model(ARGS.dir_mlflow_model)
    Y_pred_test = model_pipeline.predict(X_test)
    print(classification_report(Y_test, Y_pred_test))
    return


def main():
    file_csv = "dataset/water_potability.csv"
    dir_mlflow_model = "model_for_production"
    validate_prefixes = False

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--file_csv", default=file_csv, type=str, help="full path to dataset csv file"
    )
    parser.add_argument(
        "--dir_mlflow_model",
        default=dir_mlflow_model,
        type=str,
        help="full path to directory containing mlflow model",
    )
    parser.add_argument(
        "--validate_prefixes",
        default=validate_prefixes,
        action="store_true",
        help="run pipeline parameter prefix validation (regression guard)",
    )

    ARGS, unparsed = parser.parse_known_args()
    
    if ARGS.validate_prefixes:
        success = validate_pipeline_param_prefixes()
        if not success:
            sys.exit(1)
    else:
        test_ml_pipeline(ARGS)
    return


if __name__ == "__main__":
    main()
