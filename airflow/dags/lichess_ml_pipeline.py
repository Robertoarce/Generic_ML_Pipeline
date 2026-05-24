import os
import sys
import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

# Ensure the root workspace path is on the Python path
workspace_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

from src.data_ingestion import LichessDataIngestor
from src.feature_engineering import ChessFeatureEngineer
from src.benchmark import ChessPipelineBenchmarker
from src.drift_detector import ChessDriftDetector
from src.online_learning import ChessOnlineLearner

default_args = {
    'owner': 'chess_mlops_engineer',
    'start_date': days_ago(1),
    'retries': 1,
    'retry_delay': datetime.timedelta(minutes=5),
}

def ingest_recent_games(**kwargs):
    """
    Airflow task that polls Lichess API for GM games or generates synthetic seed games.
    """
    print("Ingesting recent games from Lichess / local generator...")
    ingestor = LichessDataIngestor()
    # Attempt to query live API first, falls back to local cache or seed
    ingestor.download_multi_players(games_per_player=15)
    print("Games ingestion complete.")

def extract_tactical_features(**kwargs):
    """
    Airflow task to execute feature engineering on ingested raw PGNs.
    """
    print("Executing feature extraction engineering...")
    raw_path = "data/raw_games.pgn"
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw PGN file not found: {raw_path}")
        
    engineer = ChessFeatureEngineer()
    df = engineer.process_pgn_file(raw_path)
    engineer.save_features(df)
    print("Feature engineering complete.")

def benchmark_pipeline_configurations(**kwargs):
    """
    Airflow task that runs the benchmarking suite to compare hyperparameter grids
    and updates the registered models in MLflow.
    """
    print("Launching benchmarking suite grid search...")
    benchmarker = ChessPipelineBenchmarker()
    results = benchmarker.run_benchmark()
    print("Benchmarking suite completed.")
    print(f"Registered model summary:\n{results.to_string()}")

def detect_drift_and_online_retrain(**kwargs):
    """
    Airflow task that monitors incoming feature distributions and concept shifts,
    logs results, and performs incremental retraining updates.
    """
    print("Simulating recent production stream checks...")
    processed_path = "data/processed_features.csv"
    if not os.path.exists(processed_path):
        raise FileNotFoundError("Reference feature store not found.")
        
    import pandas as pd
    df = pd.read_csv(processed_path)
    
    # Grab a fresh sample representing incoming production stream
    stream_batch = df.sample(min(len(df), 100), random_state=88)
    
    # Check drift
    print("Executing statistical drift detection tests...")
    detector = ChessDriftDetector()
    report = detector.detect_drift(stream_batch)
    print(f"Drift check complete. Skew detected: {report['overall_drift_detected']}")
    
    # Update active Production model incrementally via warm-starts
    print("Running incremental warm-start learning retrain...")
    learner = ChessOnlineLearner()
    run_id, updated_acc = learner.incremental_update(stream_batch)
    print(f"Online learning update complete (Accuracy: {updated_acc:.4f})")

with DAG(
    'lichess_winner_mlops_pipeline',
    default_args=default_args,
    description='End-to-End Chess Winner Prediction ML Pipeline with MLflow & Drift Monitoring',
    schedule_interval='@daily',
    catchup=False,
) as dag:

    ingest_games_task = PythonOperator(
        task_id='ingest_games',
        python_callable=ingest_recent_games,
    )

    feature_engineering_task = PythonOperator(
        task_id='extract_features',
        python_callable=extract_tactical_features,
    )

    benchmark_models_task = PythonOperator(
        task_id='benchmark_configurations',
        python_callable=benchmark_pipeline_configurations,
    )

    drift_and_online_learning_task = PythonOperator(
        task_id='detect_drift_and_retrain',
        python_callable=detect_drift_and_online_retrain,
    )

    # Define DAG Topology
    ingest_games_task >> feature_engineering_task >> [benchmark_models_task, drift_and_online_learning_task]
