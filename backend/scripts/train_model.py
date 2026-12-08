import argparse
import json
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ml.feature_engineering import MODEL_FEATURES


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate interview performance scoring models.")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        default=bool(os.environ.get("ALLOW_SYNTHETIC", "1")),
        help="Allow training from heuristic imitation / synthetic benchmark fixtures when human ratings are unavailable.",
    )
    return parser.parse_args()


def run():
    args = parse_args()
    print("--- Interview Performance Model Training & Evaluation ---")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # 1. Load Data
    train_path = os.path.join(base_dir, "data", "processed", "train_features.csv")
    test_path = os.path.join(base_dir, "data", "processed", "test_features.csv")
    data_manifest_path = os.path.join(base_dir, "data", "processed", "training_data_manifest.json")

    if not os.path.isfile(train_path) or not os.path.isfile(test_path):
        raise FileNotFoundError(f"Processed feature CSVs not found in {os.path.dirname(train_path)}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if not os.path.isfile(data_manifest_path):
        raise ValueError(
            "Training data has no provenance manifest. Refusing to train from unverified "
            "or synthetic feature rows."
        )

    with open(data_manifest_path, encoding="utf-8") as manifest_file:
        data_manifest = json.load(manifest_file)

    is_synthetic = data_manifest.get("synthetic") is True or data_manifest.get("feature_provenance") == "synthetic"

    if is_synthetic and not args.allow_synthetic:
        raise ValueError(
            "Training data provenance does not verify measured features and human ratings "
            "for the supplied dataset. Use --allow-synthetic to train a heuristic imitation benchmark."
        )

    if (
        not isinstance(data_manifest, dict)
        or data_manifest.get("feature_schema_version") != 1
        or data_manifest.get("feature_names") != MODEL_FEATURES
        or not isinstance(data_manifest.get("row_count"), int)
        or data_manifest["row_count"] < 20
        or data_manifest["row_count"] != len(train_df) + len(test_df)
    ):
        raise ValueError("Training data provenance manifest schema does not match the current feature specification.")

    if len(train_df) < 20 or test_df.empty:
        raise ValueError("Training requires at least 20 training rows and a non-empty held-out test set.")

    if is_synthetic:
        print("[PROVENANCE WARNING] Labeled human-rated interview dataset is not yet collected.")
        print("[PROVENANCE WARNING] Training model as a heuristic imitation benchmark.")
        print("[PROVENANCE WARNING] Production model validation remains blocked until legitimate human ratings are obtained.")
    else:
        print("Data provenance verified: measured features with human ratings.")

    drop_cols = ["participant_id", "answer_id", "target_overall_score"]
    X_train_raw = train_df.drop(columns=[col for col in drop_cols if col in train_df.columns])
    y_train = train_df["target_overall_score"]

    X_test_raw = test_df.drop(columns=[col for col in drop_cols if col in test_df.columns])
    y_test = test_df["target_overall_score"]

    if list(X_train_raw.columns) != MODEL_FEATURES or list(X_test_raw.columns) != MODEL_FEATURES:
        raise ValueError("Training and test CSV columns must exactly match the ordered model feature schema.")

    # 2. Load or Build Preprocessing Pipeline
    pipeline_path = os.path.join(base_dir, "models", "feature_pipeline.pkl")
    from ml.feature_engineering import build_preprocessing_pipeline, save_pipeline

    if os.path.isfile(pipeline_path):
        pipeline = joblib.load(pipeline_path)
    else:
        pipeline = build_preprocessing_pipeline()
        pipeline.fit(X_train_raw)
        save_pipeline(pipeline, pipeline_path)

    pipeline_features = getattr(pipeline, "feature_names_in_", None)
    if pipeline_features is None or [str(name) for name in pipeline_features] != MODEL_FEATURES:
        pipeline = build_preprocessing_pipeline()
        pipeline.fit(X_train_raw)
        save_pipeline(pipeline, pipeline_path)

    # 3. Transform Data
    X_train = pipeline.transform(X_train_raw)
    X_test = pipeline.transform(X_test_raw)

    print("\n--- Evaluating Baseline Models ---")
    models = {
        "Linear Regression": LinearRegression(),
        "SVM (RBF)": SVR(),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Random Forest (Default)": RandomForestRegressor(random_state=42),
    }

    baseline_metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        baseline_metrics[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}
        print(f"{name: <25} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

    # 4. Hyperparameter Tuning for Random Forest
    print("\nOptimizing Random Forest with GridSearchCV...")
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
    }

    grid_search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    # 5. Final Evaluation
    best_rf = grid_search.best_estimator_
    preds = best_rf.predict(X_test)
    final_mae = float(mean_absolute_error(y_test, preds))
    final_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    final_r2 = float(r2_score(y_test, preds))

    print(f"\nBest RF Params: {grid_search.best_params_}")
    print(f"Final Held-Out Test Metrics -> MAE: {final_mae:.4f} | RMSE: {final_rmse:.4f} | R2: {final_r2:.4f}")

    # 6. Save Model and Provenance Manifest
    model_path = os.path.join(base_dir, "models", "rf_model.pkl")
    joblib.dump(best_rf, model_path)

    model_manifest = {
        "model_name": "performance_scoring_random_forest",
        "model_version": "1.0.0",
        "feature_schema_version": 1,
        "feature_names": MODEL_FEATURES,
        "feature_provenance": "synthetic" if is_synthetic else "measured",
        "target_provenance": "synthetic_heuristics" if is_synthetic else "human_ratings",
        "synthetic": is_synthetic,
        "is_heuristic_imitation": is_synthetic,
        "training_rows": len(train_df),
        "test_rows": len(test_df),
        "transformed_feature_count": int(X_train.shape[1]),
        "best_hyperparameters": grid_search.best_params_,
        "evaluation_metrics": {
            "test_mae": round(final_mae, 4),
            "test_rmse": round(final_rmse, 4),
            "test_r2": round(final_r2, 4),
            "baseline_comparisons": baseline_metrics,
        },
        "validation_status": (
            "production_validation_blocked_pending_human_ratings"
            if is_synthetic
            else "validated_human_ratings"
        ),
        "disclaimer": (
            "Model trained on heuristic-generated targets as a heuristic imitation benchmark. "
            "Production model validation remains blocked until legitimate human ratings are obtained."
            if is_synthetic
            else "Validated against human-rated rubric ground truth."
        ),
    }

    for target_dir in [os.path.join(base_dir, "models"), os.path.join(base_dir, "backend", "models")]:
        os.makedirs(target_dir, exist_ok=True)
        target_model_path = os.path.join(target_dir, "rf_model.pkl")
        target_manifest_path = os.path.join(target_dir, "rf_model_manifest.json")
        joblib.dump(best_model, target_model_path)
        with open(target_manifest_path, "w", encoding="utf-8") as manifest_file:
            json.dump(model_manifest, manifest_file, indent=2)
        print(f"Saved trained Random Forest model and manifest to {target_dir}")



if __name__ == "__main__":
    run()