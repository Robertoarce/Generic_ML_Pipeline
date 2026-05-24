# ♟️ Lichess Winner Prediction - End-to-End MLOps System

A production-grade, containerized Machine Learning and MLOps system built to predict the outcome of games played on [lichess.org](https://lichess.org) (White Win, Black Win, or Draw). 

This system demonstrates a complete real-world enterprise ML lifecycle, incorporating raw PGN data ingestion, tactical chess-specific feature engineering, hyperparameter benchmarking, **MLflow experiment tracking & model registry**, **automated feature & concept drift monitoring**, **online incremental retraining loops**, **Apache Airflow orchestration**, and a premium dark-themed **Streamlit analytics dashboard**.

---

## 🏗️ Architecture Flow

```
  [Lichess.org REST API / Mock Ingestor]
                   │
                   ▼ (Raw PGN Notation)
      [Tactical Chess Feature Engineer]  ◄─── (python-chess & Move Clock parsing)
                   │
                   ▼ (Processed Tabular CSV)
 ┌─────────────────┴─────────────────┐
 │                                   │
 ▼                                   ▼
[Benchmarking Suite (Grid)]        [Online Stream Ingestor]
 │                                   │
 ├─► Models: LightGBM, RF, LogReg    ├─► Warm-Start Classifier Re-fit
 ├─► Balancing: SMOTE, ROS, Weights  ├─► Compute KS-Test & PSI (Drift)
 │                                   │
 ▼                                   ▼
[MLflow Experiment Tracking]       [MLflow Model Registry]
 └─────────────────┬─────────────────┘
                   │ (Query active Production models)
                   ▼
┌────────────────────────────────────────────────────────┐
│               Sleek Glassmorphic Dashboard             │
├────────────────────────────────────────────────────────┤
│ • Interactive Ingestion (Lichess Live & Mock Seeds)    │
│ • Suite Benchmarking Comparison plots                  │
│ • MLflow Registry Promotion Console                    │
│ • Real-time Statistical Drift warning alerts           │
│ • Live Winner Predictor (Inference via Game URL / ID)  │
└────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Structure

```
├── airflow/
│   ├── dags/
│   │   └── lichess_ml_pipeline.py  # Airflow DAG topology definition
│   └── Dockerfile                  # Modified Airflow image containing ML packages
├── dashboard/
│   └── app.py                      # Premium Streamlit user interface
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py           # Ingestion client and seed data generator
│   ├── feature_engineering.py      # python-chess PGN moves parser & metrics
│   ├── models.py                   # Imbalanced-learn preprocessing & model pipelines
│   ├── benchmark.py                # Hyperparameter grid logger for MLflow
│   ├── drift_detector.py           # Kolmogorov-Smirnov and PSI statistics
│   ├── registry.py                 # MLflow registry interface client
│   └── online_learning.py          # Incremental warm-start retrainer
├── config.yaml                     # Unified pipeline configuration file
├── docker-compose.yaml             # Single-command environment orchestrator
├── run_pipeline.py                 # Offline local verification CLI
└── requirements.txt                # Unified core Python dependencies
```

---

## ⚡ Quickstart Guide (Docker Compose)

The entire environment is fully containerized and shares metrics and configurations via shared volumes. You only need **Docker** installed.

### 1. Spin up the Containers
From the root folder of the project, run:
```bash
docker compose up --build
```

This single command automatically spins up three integrated services:
1. **MLflow Tracking Server** (Port `5000`)
2. **Streamlit Premium Dashboard** (Port `8501`)
3. **Apache Airflow Orchestrator** (Port `8080`)

### 2. Access the Interfaces
Once the builds finish and the services report healthy, open your browser:

* **Streamlit Dashboard**: [http://localhost:8501](http://localhost:8501)
  * *Your central cockpit to execute benchmarks, inspect drift metrics, promote registry versions, and make live winner predictions.*
* **MLflow Tracking UI**: [http://localhost:5000](http://localhost:5000)
  * *Visualizes run comparison plots, parameters, and logged model weights/artifacts.*
* **Apache Airflow UI**: [http://localhost:8080](http://localhost:8080)
  * *DAG monitoring and execution controls. Credentials: **Username**: `admin` | **Password**: `admin`*

---

## ♟️ In-Depth Component Walkthrough

### 1. Advanced Tactical Feature Engineering (`src/feature_engineering.py`)
Standard meta-predictions rely only on Elo ratings. Our parser reads raw game moves using the standard `chess` library to extract deep tactical markers:
* **Move Time Clocks**: Regex parsing of PGN clock comments (e.g. `[%clk 0:02:58]`) calculates exact move durations. The feature `avg_move_time_diff` flags who is under time-pressure.
* **Material Imbalance Timelines**: Tracks material values (Pawn=1, Knight=3, Bishop=3, Rook=5, Queen=9) at Move 10, 20, and 30.
* **Checks & Castling**: Captures king safety by calculating checks delivered and checking castling execution.

### 2. Statistical Drift Monitoring (`src/drift_detector.py`)
As chess tournaments shift, user ratings and playstyles skew. The dashboard features a **Drift Monitoring Suite** running two main statistical tests:
* **Feature Drift (Kolmogorov-Smirnov Test)**: Computes `ks_2samp` comparing incoming rating differences to training reference datasets. p-values < `0.01` trigger significant warnings.
* **Feature Stability (Population Stability Index - PSI)**:
  $$PSI = \sum_{i=1}^{B} \left( Actual_i - Expected_i \right) \times \ln\left( \frac{Actual_i}{Expected_i} \right)$$
  Scores $\ge 0.25$ signal high distribution skew and trigger retraining alerts.
* **Concept Drift (Chi-Square Goodness-of-Fit)**: Compares shifting ratios of outcome labels (`white_win`, `black_win`, `draw`) to flag system changes.

### 3. MLflow Tracking & Registry wrapper (`src/registry.py`)
Ensures clean decoupling of models and code. The code registers the champion from benchmarking under the name `chess-winner-predictor`. Using dropdown forms in the **MLflow Registry** dashboard tab, you can programmatically move versions between stages (`Staging`, `Production`, `Archived`).

### 4. Interactive Live Game Winner Predictor
Under the **Live Predictor** tab, enter any completed or active Lichess game URL or ID (e.g., `https://lichess.org/R79dF9WJ` or just `R79dF9WJ`).
The backend:
1. Calls Lichess's open export API to pull raw game metadata and moves in real-time.
2. Extracts all features dynamically.
3. Automatically queries the MLflow Model Registry for the active `Production` champion.
4. Feeds features to the model and renders a premium glassmorphic visual breakdown of win, loss, and draw percentages complete with feature breakdown details.
