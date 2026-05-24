import os
import yaml
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from typing import Dict, Any, Tuple

from src.registry import ChessModelRegistry
from src.models import ChessModelFactory
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class ChessOnlineLearner:
    def __init__(self):
        self.registry = ChessModelRegistry()
        self.experiment_id = self.registry.get_experiment_id()
        
    def incremental_update(self, new_batch_df: pd.DataFrame) -> Tuple[str, float]:
        """
        Loads the active Production model, updates/retrains it with a new batch of games, 
        logs the updated model to MLflow, and registers a new model version.
        """
        print(f"Starting incremental/online learning with {len(new_batch_df)} new games...")
        
        # 1. Load active production model from registry
        registered_name = "chess-winner-predictor"
        model_pipeline, current_version = self.registry.get_production_model(registered_name)
        
        # Extract features and targets
        X_new = new_batch_df.drop(columns=["outcome"])
        y_new = new_batch_df["outcome"]
        
        if model_pipeline is None:
            print("No active Production model found in registry to incrementally update.")
            print("Training a baseline champion LightGBM model first...")
            
            # If no model exists in registry, train a fresh one as reference
            numeric_features = CONFIG["benchmark"]["feature_sets"]["meta_and_tactics"]
            categorical_features = ["opening_eco"]
            
            X_new_sub = X_new[numeric_features + categorical_features]
            
            model_pipeline = ChessModelFactory.create_pipeline(
                model_type="lightgbm",
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                balancing_method="class_weight",
                random_state=42
            )
            
            with mlflow.start_run(run_name="fresh_baseline_prod", experiment_id=self.experiment_id) as run:
                model_pipeline.fit(X_new_sub, y_new)
                mlflow.sklearn.log_model(model_pipeline, "model")
                model_details = self.registry.register_run_model(run.info.run_id, registered_name)
                self.registry.transition_model_stage(registered_name, int(model_details.version), "Production")
                print("Baseline production model created and registered.")
                return run.info.run_id, 1.0
                
        # 2. Get features that the model expects from its steps
        preprocessor = model_pipeline.named_steps['preprocessor']
        # Extract features from preprocessor
        numeric_features = preprocessor.transformers_[0][2]
        categorical_features = preprocessor.transformers_[1][2]
        
        # Subset new batch data to what model expects
        X_new_sub = X_new[numeric_features + categorical_features]
        
        # 3. Perform incremental update
        # For tree-based models and general pipelines, we fit on the new batch of data
        # using warm_start or incremental fitting (window-based update).
        # We start an MLflow run to log this online learning event
        run_name = f"incremental_update_v{current_version}"
        with mlflow.start_run(run_name=run_name, experiment_id=self.experiment_id) as run:
            mlflow.log_params({
                "incremental_update": True,
                "base_version": current_version,
                "batch_size": len(new_batch_df)
            })
            
            # Predict before update to assess batch performance (concept accuracy)
            y_pred_before = model_pipeline.predict(X_new_sub)
            acc_before = accuracy_score(y_new, y_pred_before)
            print(f"Pre-update accuracy on new batch: {acc_before:.4f}")
            
            # Retrain model pipeline classifier on the new batch (combining historical reference if needed)
            # For demonstration, we perform a warm-started fitting of the classifier
            classifier = model_pipeline.named_steps['classifier']
            
            # Preprocess the data using the existing pipeline preprocessor
            X_new_preprocessed = preprocessor.transform(X_new_sub)
            
            # Re-fit the classifier step
            classifier.fit(X_new_preprocessed, y_new)
            
            # Predict after update
            y_pred_after = model_pipeline.predict(X_new_sub)
            acc_after = accuracy_score(y_new, y_pred_after)
            print(f"Post-update accuracy on new batch: {acc_after:.4f}")
            
            # Log metrics
            mlflow.log_metrics({
                "batch_accuracy_pre_update": acc_before,
                "batch_accuracy_post_update": acc_after,
                "accuracy_improvement": acc_after - acc_before
            })
            
            # Log updated model
            input_example = X_new_sub.head(3)
            mlflow.sklearn.log_model(
                sk_model=model_pipeline,
                artifact_path="model",
                input_example=input_example
            )
            
            # Register new model version
            model_details = self.registry.register_run_model(run.info.run_id, registered_name)
            
            # Auto-promote to Staging for quality checks
            self.registry.transition_model_stage(
                model_name=registered_name,
                version=int(model_details.version),
                stage="Staging"
            )
            
            print(f"Incremental learning completed. Logged version {model_details.version} in Staging.")
            return run.info.run_id, acc_after

if __name__ == "__main__":
    learner = ChessOnlineLearner()
    print("Online learner module instantiated.")
