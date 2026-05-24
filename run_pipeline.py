import os
import argparse
import pandas as pd
import numpy as np

from src.data_ingestion import LichessDataIngestor
from src.feature_engineering import ChessFeatureEngineer
from src.benchmark import ChessPipelineBenchmarker
from src.drift_detector import ChessDriftDetector
from src.online_learning import ChessOnlineLearner
from src.registry import ChessModelRegistry

def run_full_pipeline(num_games: int = 1000):
    print("======================================================================")
    print("      LAUNCHING LICHESS WINNER PREDICTION ML END-TO-END PIPELINE      ")
    print("======================================================================\n")

    # Step 1: Ingest Data
    print(">>> STEP 1: Ingesting chess PGN game data...")
    ingestor = LichessDataIngestor()
    # Create the raw directory if needed and generate high-fidelity PGN games
    raw_path = "data/raw_games.pgn"
    ingestor.generate_seed_data(file_path=raw_path, num_games=num_games)
    print(f"Ingestion complete: raw data stored at '{raw_path}'\n")

    # Step 2: Feature Engineering
    print(">>> STEP 2: Running feature engineering on raw PGNs...")
    engineer = ChessFeatureEngineer()
    processed_df = engineer.process_pgn_file(raw_path)
    processed_path = "data/processed_features.csv"
    engineer.save_features(processed_df, processed_path)
    print(f"Feature engineering complete: tabular data saved at '{processed_path}'\n")

    # Step 3: Benchmarking Suite
    print(">>> STEP 3: Starting MLflow Model Benchmarking Suite...")
    benchmarker = ChessPipelineBenchmarker()
    results = benchmarker.run_benchmark()
    print("Benchmark complete! Best model successfully registered to MLflow and staged.")
    print("Summary of top models:")
    print(results.sort_values(by="f1_weighted", ascending=False).head(3).to_string(index=False))
    print("")

    # Step 4: Concept & Feature Drift Simulation
    print(">>> STEP 4: Simulating production stream and checking for drift...")
    # To simulate drift, we create a perturbed current batch
    # where the player rating differences are extremely skewed (e.g. adding 400 Elo to White rating)
    reference_df = pd.read_csv(processed_path)
    
    # Normal stream batch (no drift)
    normal_stream = reference_df.sample(200, random_state=42).copy()
    
    # Skewed stream batch (injected drift: skewing Elo and changing outcome ratios)
    drifted_stream = reference_df.sample(200, random_state=100).copy()
    drifted_stream["white_rating"] += 450
    drifted_stream["rating_diff"] += 450
    # Also skew the outcome so white wins almost everything
    drifted_stream["outcome"] = np.random.choice(
        ["white_win", "black_win", "draw"], 
        size=len(drifted_stream), 
        p=[0.85, 0.10, 0.05]
    )
    
    detector = ChessDriftDetector()
    print("\n[A] Running Drift Check on NORMAL Stream Batch:")
    normal_report = detector.detect_drift(normal_stream)
    print(f"--> Overall Drift Detected in Normal Batch: {normal_report['overall_drift_detected']}")
    
    print("\n[B] Running Drift Check on Skewed/Drifted Stream Batch:")
    drift_report = detector.detect_drift(drifted_stream)
    print(f"--> Overall Drift Detected in Drifted Batch: {drift_report['overall_drift_detected']}")
    # Print the specific features that drifted
    drifted_features = [f for f, met in drift_report["feature_drift"].items() if met["drift_detected"]]
    print(f"--> Specific drifted features: {drifted_features}")
    print(f"--> Label drift status: {drift_report['label_drift']['drift_detected']}\n")

    # Step 5: Online / Incremental Learning Retraining
    print(">>> STEP 5: Simulating Online Learning incremental update...")
    learner = ChessOnlineLearner()
    # Promote a model to Production first so we can update it
    registry = ChessModelRegistry()
    try:
        # Promote Version 1 of chess-winner-predictor to Production
        registry.transition_model_stage("chess-winner-predictor", 1, "Production")
        print("Promoted version 1 of 'chess-winner-predictor' to Production for online learning test.")
    except Exception as e:
        print(f"Note on production promotion: {e}")
        
    # Run incremental update on the fresh new batch
    run_id, updated_acc = learner.incremental_update(normal_stream)
    print(f"Incremental update complete! Logged updated model to MLflow (Accuracy: {updated_acc:.4f})\n")

    print("======================================================================")
    print("       END-TO-END PIPELINE COMPLETED SUCCESSFULLY (CLI PREVIEW)       ")
    print("======================================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full Lichess Winner Prediction ML Pipeline.")
    parser.add_argument("--games", type=int, default=300, help="Number of simulated games to generate/process.")
    args = parser.parse_args()
    run_full_pipeline(args.games)
