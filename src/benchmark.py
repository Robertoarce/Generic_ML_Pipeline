import os
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, log_loss, classification_report
import mlflow
import mlflow.sklearn
from mlflow.models import ModelSignature
from mlflow.types import Schema, ColSpec

from src.models import ChessModelFactory
from src.registry import ChessModelRegistry
from src.data_ingestion import LichessDataIngestor
from src.feature_engineering import ChessFeatureEngineer

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class ChessPipelineBenchmarker:
    def __init__(self):
        self.registry = ChessModelRegistry()
        self.experiment_id = self.registry.get_experiment_id()
        
    def prepare_data(self) -> pd.DataFrame:
        """
        Ensures raw and processed features data exist, generating synthetic seed data if missing.
        """
        processed_path = CONFIG["data"]["processed_data_path"]
        raw_path = CONFIG["data"]["raw_data_path"]
        
        if os.path.exists(processed_path):
            print(f"Loading existing processed features from {processed_path}")
            return pd.read_csv(processed_path)
            
        print("Processed features file not found. Running ingestion and feature engineering...")
        if not os.path.exists(raw_path):
            print("Raw PGN games not found. Generating synthetic seed dataset first...")
            ingestor = LichessDataIngestor()
            ingestor.generate_seed_data(num_games=CONFIG["data"]["seed_games_count"])
            
        engineer = ChessFeatureEngineer()
        df = engineer.process_pgn_file(raw_path)
        engineer.save_features(df, processed_path)
        return df

    def run_benchmark(self) -> pd.DataFrame:
        """
        Runs the benchmark suite over combinations of feature sets, models, and balancing techniques.
        Logs every run to MLflow and registers the champion model in the Model Registry.
        """
        df = self.prepare_data()
        
        # Prepare targets and split
        X = df.drop(columns=["outcome"])
        y = df["outcome"]
        
        # Map outcomes to integers to avoid metric warnings
        # outcome labels: 'white_win', 'black_win', 'draw'
        # Split train/test (80/20) split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=CONFIG["benchmark"]["random_state"]
        )
        
        results = []
        best_f1 = -1.0
        best_run_id = None
        
        models_to_benchmark = CONFIG["benchmark"]["models"]
        balancing_methods = CONFIG["benchmark"]["balancing_methods"]
        feature_sets = CONFIG["benchmark"]["feature_sets"]
        
        total_runs = len(models_to_benchmark) * len(balancing_methods) * len(feature_sets)
        current_run_idx = 1
        
        print(f"Starting Benchmark Suite: {total_runs} combinations...")
        
        for feature_set_name, numeric_features in feature_sets.items():
            categorical_features = ["opening_eco"]
            
            # Select relevant subsets
            X_train_sub = X_train[numeric_features + categorical_features]
            X_test_sub = X_test[numeric_features + categorical_features]
            
            for model_type in models_to_benchmark:
                for balance_method in balancing_methods:
                    run_name = f"{model_type}_{feature_set_name}_{balance_method}"
                    print(f"[{current_run_idx}/{total_runs}] Running: {run_name} ...")
                    
                    # Start MLflow run
                    with mlflow.start_run(run_id=None, experiment_id=self.experiment_id, run_name=run_name) as run:
                        # Instantiate pipeline
                        pipeline = ChessModelFactory.create_pipeline(
                            model_type=model_type,
                            numeric_features=numeric_features,
                            categorical_features=categorical_features,
                            balancing_method=balance_method,
                            random_state=CONFIG["benchmark"]["random_state"]
                        )
                        
                        # Log params
                        mlflow.log_params({
                            "model_type": model_type,
                            "feature_set": feature_set_name,
                            "balancing_method": balance_method,
                            "num_features_count": len(numeric_features),
                            "cat_features_count": len(categorical_features)
                        })
                        
                        # Fit pipeline
                        pipeline.fit(X_train_sub, y_train)
                        
                        # Predictions
                        y_pred = pipeline.predict(X_test_sub)
                        y_pred_proba = pipeline.predict_proba(X_test_sub)
                        
                        # Compute metrics
                        acc = accuracy_score(y_test, y_pred)
                        
                        # Calculate precision, recall, f1 for overall and class-specific metrics
                        p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
                        
                        # Calculate class specific metrics to monitor minority class ('draw') performance
                        report = classification_report(y_test, y_pred, output_dict=True)
                        f1_draw = report.get('draw', {}).get('f1-score', 0.0)
                        f1_white = report.get('white_win', {}).get('f1-score', 0.0)
                        f1_black = report.get('black_win', {}).get('f1-score', 0.0)
                        
                        loss = log_loss(y_test, y_pred_proba)
                        
                        # Log metrics to MLflow
                        metrics_dict = {
                            "accuracy": acc,
                            "f1_weighted": f1_w,
                            "precision_weighted": p_w,
                            "recall_weighted": r_w,
                            "f1_draw": f1_draw,
                            "f1_white_win": f1_white,
                            "f1_black_win": f1_black,
                            "log_loss": loss
                        }
                        mlflow.log_metrics(metrics_dict)
                        
                        # Save run features and metrics locally
                        results.append({
                            "run_id": run.info.run_id,
                            "run_name": run_name,
                            "model_type": model_type,
                            "feature_set": feature_set_name,
                            "balancing": balance_method,
                            "accuracy": acc,
                            "f1_weighted": f1_w,
                            "f1_draw": f1_draw,
                            "log_loss": loss
                        })
                        
                        # Track best overall model (champion criteria: highest weighted F1)
                        if f1_w > best_f1:
                            best_f1 = f1_w
                            best_run_id = run.info.run_id
                            
                        # Log Model to MLflow sk-learn flavor
                        input_example = X_test_sub.head(3)
                        
                        # Log model artifact with schema signature
                        mlflow.sklearn.log_model(
                            sk_model=pipeline,
                            artifact_path="model",
                            input_example=input_example,
                            registered_model_name=None  # will manually register best only
                        )
                        
                    current_run_idx += 1
                    
        # Summary and registration
        results_df = pd.DataFrame(results)
        results_df.to_csv("data/benchmark_results.csv", index=False)
        print("\nBenchmark Suite Completed. Results saved to 'data/benchmark_results.csv'")
        print(f"Best Model Weighted F1-Score: {best_f1:.4f} (Run ID: {best_run_id})")
        
        # Register best overall model as standard registry champion
        if best_run_id:
            try:
                registered_name = "chess-winner-predictor"
                # Register in registry
                model_details = self.registry.register_run_model(best_run_id, registered_name)
                # Auto promote to Staging for manual validation or online testing
                self.registry.transition_model_stage(
                    model_name=registered_name,
                    version=int(model_details.version),
                    stage="Staging"
                )
                print(f"Champion Model '{registered_name}' promoted to 'Staging' version {model_details.version}.")
            except Exception as e:
                print(f"Could not automatically register champion: {e}")
                
        return results_df

if __name__ == "__main__":
    benchmarker = ChessPipelineBenchmarker()
    benchmarker.run_benchmark()
