#!/usr/bin/env python
"""Real MLflow test with actual GridSearch and mlflow.start_run()"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'modeling'))

import numpy as np
import pandas as pd
import tempfile
import shutil

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, PolynomialFeatures, PowerTransformer, RobustScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import accuracy_score, f1_score

# Set MLflow tracking URI to local temporary directory
temp_mlflow_dir = tempfile.mkdtemp(prefix='mlflow_test_')
print(f"MLflow tracking directory: {temp_mlflow_dir}")
os.environ['MLFLOW_TRACKING_URI'] = f'file://{temp_mlflow_dir}'

import mlflow
from ml_model_dev import ClassificationPipeline


def generate_test_data():
    """Generate synthetic data mimicking the water potability dataset"""
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    nan_mask = np.random.choice([True, False], size=X.shape, p=[0.05, 0.95])
    X = np.where(nan_mask, np.nan, X)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    columns = [f'feat_{i}' for i in range(n_features)] + ['Potability']
    df = pd.DataFrame(np.column_stack([X, y]), columns=columns)
    train_df = df.iloc[:160].copy()
    test_df = df.iloc[160:].copy()
    return train_df, test_df


class TestDataLoader:
    def __init__(self, train_df, test_df):
        self.df_train = train_df
        self.df_test = test_df
        
    def get_data_from_data_frame(self, which_set="train"):
        if which_set == "train":
            arr = self.df_train.to_numpy()
        else:
            arr = self.df_test.to_numpy()
        X_arr, Y_arr = arr[:, :-1], arr[:, -1:].reshape(-1)
        return X_arr, Y_arr


def run_real_test(test_name, imputer_type, preprocessor_type, transformer_type, classifier_type, is_pca):
    """Run real test with actual MLflow"""
    print("\n" + "="*80)
    print(f"TEST: {test_name}")
    print("="*80)
    print(f"Configuration:")
    print(f"  - imputer: {imputer_type}")
    print(f"  - preprocessor: {preprocessor_type}")
    print(f"  - transformer: {transformer_type}")
    print(f"  - classifier: {classifier_type}")
    print(f"  - PCA: {is_pca}")
    
    # Create pipeline
    pipeline = ClassificationPipeline()
    pipeline.set_imputer(imputer_type)
    
    if preprocessor_type != "none":
        pipeline.set_preprocessor(preprocessor_type)
    
    if transformer_type != "none":
        if transformer_type == "power_box_cox":
            pipeline.set_preprocessor("min_max")
        else:
            pipeline.set_preprocessor("std")
        pipeline.set_transformer(transformer_type)
    
    if is_pca:
        pipeline.set_pca(10)
    
    pipeline.set_classifier(classifier_type)
    pipeline.build_pipeline()
    
    print(f"\n[1] Pipeline steps: {[name for name, _ in pipeline.clf_pipeline.steps]}")
    print(f"[2] Parameter space keys: {list(pipeline.clf_pipeline_params.keys())}")
    
    # Validate parameter prefixes
    step_names = set(name for name, _ in pipeline.clf_pipeline.steps)
    all_valid = True
    for param in pipeline.clf_pipeline_params.keys():
        prefix = param.split('__')[0]
        if prefix not in step_names:
            print(f"  ✗ ERROR: Parameter '{param}' has invalid prefix '{prefix}'")
            all_valid = False
    
    if not all_valid:
        return False
    
    print(f"[3] ✓ All parameter prefixes match step names")
    
    # Generate data
    train_df, test_df = generate_test_data()
    data_loader = TestDataLoader(train_df, test_df)
    X_train, y_train = data_loader.get_data_from_data_frame("train")
    X_test, y_test = data_loader.get_data_from_data_frame("test")
    
    # Simplified params for quick test
    simple_params = {}
    for k, v in pipeline.clf_pipeline_params.items():
        if isinstance(v, list):
            simple_params[k] = v[:1]
        elif hasattr(v, '__iter__') and len(v) > 0:
            simple_params[k] = [v[0]]
        else:
            simple_params[k] = [v]
    
    print(f"\n[4] Running GridSearch with simplified params...")
    print(f"    Params: {simple_params}")
    
    k_fold = KFold(n_splits=2, shuffle=True, random_state=42)
    grid = GridSearchCV(
        pipeline.clf_pipeline,
        simple_params,
        scoring='f1',
        cv=k_fold,
        n_jobs=1
    )
    
    grid.fit(X_train, y_train)
    
    print(f"[5] ✓ GridSearch completed!")
    print(f"    Best CV score: {grid.best_score_:.4f}")
    print(f"    Best params: {grid.best_params_}")
    
    # Test prediction
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    test_f1 = f1_score(y_test, y_pred)
    print(f"[6] ✓ Prediction works, test F1: {test_f1:.4f}")
    
    # REAL MLflow logging
    print(f"\n[7] Starting REAL MLflow run...")
    
    mlflow.set_experiment("water_potability_fix_test")
    experiment = mlflow.get_experiment_by_name("water_potability_fix_test")
    print(f"    Experiment ID: {experiment.experiment_id}")
    
    model_log_str = f"{imputer_type}_{preprocessor_type}_{transformer_type}_{'pca' if is_pca else 'no_pca'}_{classifier_type}"
    print(f"    Model log name: {model_log_str}")
    
    with mlflow.start_run(experiment_id=experiment.experiment_id):
        run = mlflow.active_run()
        print(f"    ✓ mlflow.start_run() succeeded, run ID: {run.info.run_id}")
        
        mlflow.sklearn.log_model(best_model, model_log_str)
        print(f"    ✓ mlflow.sklearn.log_model() succeeded")
        
        mlflow.log_params(grid.best_params_)
        print(f"    ✓ mlflow.log_params() succeeded, logged {len(grid.best_params_)} params")
        
        mlflow.log_metric("cv_f1_score", grid.best_score_)
        mlflow.log_metric("test_f1_score", test_f1)
        print(f"    ✓ mlflow.log_metric() succeeded")
        
        run_id = run.info.run_id
    
    print(f"    ✓ MLflow run completed successfully")
    
    # Verify the run was logged
    print(f"\n[8] Verifying MLflow run was persisted...")
    logged_run = mlflow.get_run(run_id)
    print(f"    Run status: {logged_run.info.status}")
    print(f"    Logged params: {dict(logged_run.data.params)}")
    print(f"    Logged metrics: {dict(logged_run.data.metrics)}")
    
    print(f"\n[9] ✓ TEST PASSED - ALL STEPS COMPLETED SUCCESSFULLY")
    return True


def main():
    print("\n" + "#"*80)
    print("# REAL MLflow TEST WITH ACTUAL GRIDSEARCH")
    print("#"*80)
    
    # Test key configurations
    test_configs = [
        ("Poly + PCA + LogReg", "simple", "poly", "none", "log_reg", True),
        ("Normalizer + AdaBoost", "knn", "norm", "none", "ada_boost", False),
        ("PowerBoxCox + LogReg", "iterative", "min_max", "power_box_cox", "log_reg", False),
    ]
    
    results = []
    for name, imputer, preprocessor, transformer, classifier, pca in test_configs:
        try:
            success = run_real_test(name, imputer, preprocessor, transformer, classifier, pca)
            results.append((name, success, "OK" if success else "FAILED"))
        except Exception as e:
            import traceback
            print(f"\n✗ EXCEPTION: {type(e).__name__}: {e}")
            traceback.print_exc()
            results.append((name, False, str(e)))
    
    # Cleanup
    print(f"\nCleaning up MLflow temp dir: {temp_mlflow_dir}")
    shutil.rmtree(temp_mlflow_dir, ignore_errors=True)
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for name, success, message in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {name}")
        if not success:
            print(f"   {message}")
    
    all_passed = all(success for _, success, _ in results)
    print("\n" + "="*80)
    if all_passed:
        print("ALL TESTS PASSED WITH REAL MLflow!")
    else:
        print("SOME TESTS FAILED!")
    print("="*80)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
