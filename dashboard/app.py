import io
import os
import sys
import requests
import yaml
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import datetime

# Add root folder to sys.path to enable relative imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_ingestion import LichessDataIngestor
from src.feature_engineering import ChessFeatureEngineer
from src.registry import ChessModelRegistry
from src.drift_detector import ChessDriftDetector
from src.online_learning import ChessOnlineLearner
from src.benchmark import ChessPipelineBenchmarker
from src.models import ChessModelFactory

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

# Page configuration
st.set_page_config(
    page_title="Lichess Winner MLOps Dashboard",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Dark Theme + Glassmorphism)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

/* Apply font */
html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

/* Background and overall styling */
.stApp {
    background: radial-gradient(circle at top right, #161e38 0%, #0a0e1a 60%, #030712 100%);
    color: #e2e8f0;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: rgba(22, 32, 50, 0.4);
    padding: 6px 12px;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    white-space: pre-wrap;
    background-color: transparent;
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
    transition: all 0.2s ease-in-out;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #38bdf8;
    background-color: rgba(255, 255, 255, 0.03);
}
.stTabs [aria-selected="true"] {
    color: #38bdf8 !important;
    background-color: rgba(56, 189, 248, 0.1) !important;
    border-bottom: 2px solid #38bdf8 !important;
}

/* Cards styling */
.stCard {
    background: rgba(22, 32, 50, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 10px 30px 0 rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(10px);
    margin-bottom: 20px;
    transition: transform 0.2s ease;
}
.stCard:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.2);
}

.highlight-blue { color: #38bdf8; font-weight: 700; }
.highlight-green { color: #34d399; font-weight: 700; }
.highlight-purple { color: #a78bfa; font-weight: 700; }
.highlight-red { color: #f87171; font-weight: 700; }

.status-badge-green {
    background-color: rgba(52, 211, 153, 0.15);
    color: #34d399;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
    border: 1px solid rgba(52, 211, 153, 0.3);
}

.status-badge-red {
    background-color: rgba(248, 113, 113, 0.15);
    color: #f87171;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
    border: 1px solid rgba(248, 113, 113, 0.3);
}

</style>
""", unsafe_allow_html=True)

# Helper function to generate cards
def make_card(title, value, color_class="highlight-blue", subtext=""):
    st.markdown(f"""
    <div class="stCard">
        <span style="font-size: 13px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em;">{title}</span>
        <h2 class="{color_class}" style="margin: 8px 0 2px 0; font-size: 36px; font-weight: 700; letter-spacing: -0.02em;">{value}</h2>
        <span style="font-size: 12px; color: #64748b; font-weight: 500;">{subtext}</span>
    </div>
    """, unsafe_allow_html=True)

# Instantiate clients
registry = ChessModelRegistry()
detector = ChessDriftDetector()
learner = ChessOnlineLearner()

# Fetch metadata for display
processed_path = CONFIG["data"]["processed_data_path"]
ref_games_count = 0
if os.path.exists(processed_path):
    try:
        ref_df = pd.read_csv(processed_path)
        ref_games_count = len(ref_df)
    except Exception:
        pass

# Retrieve active champion information
champion_model, champion_version = registry.get_production_model("chess-winner-predictor")
champion_details = "None"
if champion_version:
    champion_details = f"v{champion_version} (Production)"

# Retrieve drift status
drift_history = detector.get_drift_history()
drift_badge = '<span class="status-badge-green">STABLE</span>'
drift_sub = "No feature or concept drift detected."
if drift_history:
    latest_check = drift_history[-1]
    if latest_check["overall_drift_detected"]:
        drift_badge = '<span class="status-badge-red">DRIFT DETECTED</span>'
        drift_sub = "Distribution shifts logged in ratings."

# Dashboard Layout
st.markdown("<h1 style='text-align: left; font-size: 40px; font-weight: 700; margin-bottom: 25px;'>♟️ Lichess Winner outcome <span style='color: #38bdf8;'>MLOps System</span></h1>", unsafe_allow_html=True)

# Overview metrics columns
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    make_card("Reference Feature Store", f"{ref_games_count:,} Games", "highlight-blue", "Curated baseline datasets")
with col_m2:
    make_card("Active Champion Model", champion_details, "highlight-purple", "Currently serving live predictions")
with col_m3:
    st.markdown(f"""
    <div class="stCard">
        <span style="font-size: 13px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em;">System Drift Status</span>
        <div style="margin: 18px 0 6px 0;">{drift_badge}</div>
        <span style="font-size: 12px; color: #64748b; font-weight: 500;">{drift_sub}</span>
    </div>
    """, unsafe_allow_html=True)
with col_m4:
    make_card("Ingested Players", f"{len(CONFIG['data']['default_players'])} Elite GMs", "highlight-green", ", ".join(CONFIG['data']['default_players'][:2]) + ", ...")

# 6 Navigation tabs
tab_overview, tab_ingestion, tab_benchmarking, tab_registry, tab_drift, tab_online, tab_live = st.tabs([
    "📂 System Overview",
    "📥 Ingestion & Features",
    "📊 Benchmark Suite",
    "🎯 MLflow Registry",
    "🚨 Drift Monitoring",
    "🔄 Online Learning",
    "🔮 Live Predictor"
])

# ==================== TAB 1: OVERVIEW ====================
with tab_overview:
    st.markdown("### ♟️ Complete chess ML System Pipeline")
    st.markdown("""
    This premium MLOps dashboard displays the operations of our chess winner predictor pipeline.
    The system simulates standard production pipelines:
    1. **Data Ingestion**: Downloads game histories via Lichess REST API or runs a high-fidelity chess PGN simulator.
    2. **Tactical Feature Engineering**: Parses raw chess notation (PGNs) using `python-chess` to compute complex features (rating differences, opening groupings, castling metrics, check delivery metrics, and elapsed move time clocks).
    3. **Benchmarking Suite**: Iterates through ML models (Logistic Regression, Random Forest, LightGBM) and class balancing techniques (SMOTE, Random Over-Sampling, Class Weights) logging all metadata, scores, and weights directly to **MLflow**.
    4. **MLflow Registry**: Promotes champion models through stages (`Staging` -> `Production`) and retrieves models programmatically.
    5. **Drift Monitoring**: Uses statistical checks (Kolmogorov-Smirnov test and Population Stability Index) to verify if incoming player distributions have shifted compared to baseline training sets.
    6. **Online Learner**: Incrementally updates/retrains model weights on stream feeds in a warm-started loop.
    """)
    
    st.image("https://images.unsplash.com/photo-1529699211952-734e80c4d42b?auto=format&fit=crop&q=80&w=1200&h=400", caption="Production-Grade MLOps Orchestration", use_container_width=True)

# ==================== TAB 2: INGESTION & FEATURES ====================
with tab_ingestion:
    col_i1, col_i2 = st.columns([1, 2])
    with col_i1:
        st.markdown("#### Ingest Player Games from Lichess")
        player_name = st.selectbox("Select Player Profile", CONFIG["data"]["default_players"])
        games_to_download = st.slider("Max Games to Fetch", min_value=5, max_value=200, value=25)
        
        btn_ingest = st.button("Trigger Live Ingestion", use_container_width=True)
        if btn_ingest:
            with st.spinner(f"Querying Lichess for {player_name}..."):
                ingestor = LichessDataIngestor()
                pgn_data = ingestor.download_player_games(player_name, games_to_download)
                if pgn_data:
                    st.success(f"Successfully downloaded games for {player_name}!")
                    # Engineer features
                    engineer = ChessFeatureEngineer()
                    # Cache PGN string to parse
                    temp_pgn_file = os.path.join(CONFIG["data"]["cache_dir"], "temp_download.pgn")
                    with open(temp_pgn_file, "w", encoding="utf-8") as f:
                        f.write(pgn_data)
                    new_feats = engineer.process_pgn_file(temp_pgn_file)
                    st.dataframe(new_feats.head(5))
                else:
                    st.error("Failed to query Lichess live. Please check API status or rate limits.")
                    
        st.markdown("---")
        st.markdown("#### Seed Synthetic Dataset Generator")
        num_seed_games = st.number_input("Games to simulate", min_value=10, max_value=5000, value=1000)
        btn_seed = st.button("Generate Clean Local PGN Seed", use_container_width=True)
        if btn_seed:
            with st.spinner("Generating chess moves and headers..."):
                ingestor = LichessDataIngestor()
                ingestor.generate_seed_data(num_games=num_seed_games)
                engineer = ChessFeatureEngineer()
                df = engineer.process_pgn_file(CONFIG["data"]["raw_data_path"])
                engineer.save_features(df)
                st.rerun()
                
    with col_i2:
        st.markdown("#### Feature Engineering Output Sample")
        if os.path.exists(processed_path):
            df_feats = pd.read_csv(processed_path)
            st.dataframe(df_feats.head(10))
            
            # Feature Distributions Plot
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            fig.patch.set_facecolor('#0f172a')
            
            # Plot Rating Difference Distribution
            sns.histplot(df_feats["rating_diff"], kde=True, ax=ax[0], color="#38bdf8")
            ax[0].set_title("Player Elo Rating Difference (White - Black)", color="#e2e8f0", fontsize=10)
            ax[0].set_facecolor('#1e293b')
            ax[0].tick_params(colors="#94a3b8")
            
            # Plot Game Length Distribution
            sns.histplot(df_feats["game_length_moves"], kde=True, ax=ax[1], color="#a78bfa")
            ax[1].set_title("Game Duration in Moves", color="#e2e8f0", fontsize=10)
            ax[1].set_facecolor('#1e293b')
            ax[1].tick_params(colors="#94a3b8")
            
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Feature store is empty. Please run seed generator or ingestion first.")

# ==================== TAB 3: BENCHMARKING SUITE ====================
with tab_benchmarking:
    st.markdown("### ML Pipeline Benchmarking Framework")
    st.markdown("Benchmarking combinations of Features, Balancing Techniques, and Models directly logged to MLflow.")
    
    col_b1, col_b2 = st.columns([1, 3])
    with col_b1:
        st.markdown("#### Launch Benchmark Run")
        benchmark_games_count = st.number_input("Games to train on", min_value=100, max_value=2000, value=300)
        btn_run_benchmark = st.button("Trigger Benchmarking Suite", use_container_width=True)
        if btn_run_benchmark:
            with st.spinner("Executing grid over combinations & logging to MLflow..."):
                # Clean current features and seed with target games
                ingestor = LichessDataIngestor()
                ingestor.generate_seed_data(num_games=benchmark_games_count)
                engineer = ChessFeatureEngineer()
                df = engineer.process_pgn_file(CONFIG["data"]["raw_data_path"])
                engineer.save_features(df)
                
                benchmarker = ChessPipelineBenchmarker()
                results_df = benchmarker.run_benchmark()
                st.success("Benchmarking suite completed! Best model registered.")
                st.dataframe(results_df)
                
    with col_b2:
        results_file = "data/benchmark_results.csv"
        if os.path.exists(results_file):
            df_res = pd.read_csv(results_file)
            st.markdown("#### Performance Metrics Across Runs")
            
            # Highlight best run
            best_idx = df_res["f1_weighted"].idxmax()
            best_r = df_res.loc[best_idx]
            st.info(f"🏆 **Current Champion Run**: `{best_r['run_name']}` | Weighted F1: **{best_r['f1_weighted']:.4f}** | Accuracy: **{best_r['accuracy']:.4f}**")
            
            # Bar chart comparing accuracy and F1 weighted
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#1e293b')
            
            x = np.arange(len(df_res))
            width = 0.35
            
            ax.bar(x - width/2, df_res["accuracy"], width, label='Accuracy', color='#38bdf8')
            ax.bar(x + width/2, df_res["f1_weighted"], width, label='F1 Score (Weighted)', color='#a78bfa')
            
            ax.set_title("Benchmarked Model Performance Metrics Comparison", color="#e2e8f0", fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(df_res["run_name"], rotation=45, ha='right', color="#94a3b8")
            ax.tick_params(colors="#94a3b8")
            ax.legend(facecolor='#1e293b', edgecolor='none', labelcolor='#e2e8f0')
            ax.set_ylim(0, 1.05)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.dataframe(df_res.sort_values(by="f1_weighted", ascending=False))
        else:
            st.info("No benchmark results found. Run the suite to view comparisons.")

# ==================== TAB 4: MLFLOW MODEL REGISTRY ====================
with tab_registry:
    st.markdown("### 🎯 MLflow Model Registry UI")
    st.markdown(f"Interface connecting directly to the local MLflow server at `{CONFIG['mlflow']['tracking_uri']}`.")
    
    # Retrieve registered models from local MLflow client
    meta_list = registry.list_registered_models_metadata("chess-winner-predictor")
    
    if meta_list:
        st.markdown("#### Active Model Versions in Registry")
        
        # Display versions inside sleek tables/expanders
        for mv in meta_list:
            run_info = mv["run_info"]
            run_params = run_info.get("params", {})
            run_metrics = run_info.get("metrics", {})
            
            # Define badge depending on stage
            stage = mv["stage"]
            if stage == "Production":
                badge = f'<span class="status-badge-green">{stage}</span>'
            elif stage == "Staging":
                badge = f'<span class="status-badge-green" style="background-color: rgba(56, 189, 248, 0.15); color: #38bdf8; border-color: rgba(56, 189, 248, 0.3);">{stage}</span>'
            else:
                badge = f'<span style="background-color: rgba(148, 163, 184, 0.15); color: #94a3b8; padding: 4px 10px; border-radius: 20px; font-size: 12px; font-weight: bold; border: 1px solid rgba(148, 163, 184, 0.3);">{stage}</span>'
                
            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.5); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 18px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 18px; font-weight: 700; color: #fff;">Version {mv['version']}</span>
                    <div>{badge}</div>
                </div>
                <div style="margin-top: 10px; font-size: 14px; color: #94a3b8;">
                    <strong>Run ID</strong>: <code>{mv['run_id']}</code> | 
                    <strong>Created</strong>: {datetime.datetime.fromtimestamp(mv['creation_timestamp']/1000).strftime('%Y-%m-%d %H:%M:%S')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Layout parameters and metrics inside expanding sections
            with st.expander(f"Inspect Parameters & Performance Version {mv['version']}"):
                col_p, col_m = st.columns(2)
                with col_p:
                    st.markdown("**Model Configuration Parameters**")
                    st.json(run_params)
                with col_m:
                    st.markdown("**Validation Metrics**")
                    st.json(run_metrics)
                    
                # Action center: transition stage
                new_stage = st.selectbox(
                    f"Transition Version {mv['version']} Stage",
                    ["None", "Staging", "Production", "Archived"],
                    index=["None", "Staging", "Production", "Archived"].index(stage),
                    key=f"stage_select_{mv['version']}"
                )
                btn_transition = st.button(f"Update Version {mv['version']} Stage", key=f"btn_stage_{mv['version']}")
                if btn_transition:
                    with st.spinner("Transitioning stage..."):
                        registry.transition_model_stage("chess-winner-predictor", int(mv["version"]), new_stage)
                        st.success(f"Version {mv['version']} promoted to stage '{new_stage}'!")
                        st.rerun()
    else:
        st.info("No registered model versions found in the registry database. Run benchmarking to select and register a model!")
        
    st.markdown("---")
    st.markdown("#### Open MLflow UI Tracking Server")
    st.markdown("MLflow serves a professional web UI to visually explore metrics, hyperparameter coordinate plots, run artifacts, and lineage diagrams.")
    st.markdown("""
    <a href="http://localhost:5000" target="_blank">
        <button style="background-color: #ff8800; color: white; padding: 10px 24px; border: none; border-radius: 8px; font-size: 16px; font-weight: bold; cursor: pointer; transition: 0.2s;">
            ⚡ Open MLflow Dashboard (Port 5000)
        </button>
    </a>
    """, unsafe_allow_html=True)

# ==================== TAB 5: DRIFT MONITORING ====================
with tab_drift:
    st.markdown("### 🚨 Data Drift & Target Shift Monitoring")
    st.markdown("Continuous scoring metrics analyzing whether active game features differ from baseline datasets.")
    
    col_d1, col_d2 = st.columns([1, 2])
    with col_d1:
        st.markdown("#### Skew Stream and Test Drift")
        st.markdown("Simulate production stream changes to verify statistical triggers:")
        
        btn_skew_drift = st.button("Inject Skewed production Batch", use_container_width=True)
        if btn_skew_drift:
            with st.spinner("Simulating rating-difference inflation and label shift..."):
                if os.path.exists(processed_path):
                    ref_df = pd.read_csv(processed_path)
                    
                    # Generate skewed batch
                    skewed = ref_df.sample(200, random_state=100).copy()
                    skewed["white_rating"] += 450
                    skewed["rating_diff"] += 450
                    skewed["outcome"] = np.random.choice(
                        ["white_win", "black_win", "draw"], 
                        size=len(skewed), 
                        p=[0.85, 0.10, 0.05]
                    )
                    
                    # Detect drift
                    report = detector.detect_drift(skewed)
                    st.warning("⚠️ Skewed Production stream ingested! Drift check triggered.")
                    st.rerun()
                else:
                    st.error("No reference feature store found. Run seed generator first.")
                    
        btn_reset_drift = st.button("Ingest Normal production Batch", use_container_width=True)
        if btn_reset_drift:
            with st.spinner("Ingesting normal GM outcome batch..."):
                if os.path.exists(processed_path):
                    ref_df = pd.read_csv(processed_path)
                    normal = ref_df.sample(200, random_state=42).copy()
                    report = detector.detect_drift(normal)
                    st.success("Stable Production stream ingested.")
                    st.rerun()
                    
    with col_d2:
        if drift_history:
            latest = drift_history[-1]
            st.markdown("#### Latest Drift Diagnostics")
            
            # Label distribution shifts
            st.markdown("**Label Shifts (Prediction Outcome Distributions)**")
            ld = latest["label_drift"]
            ref_dist = ld["reference_distribution"]
            cur_dist = ld["current_distribution"]
            
            fig_l, ax_l = plt.subplots(figsize=(6, 3))
            fig_l.patch.set_facecolor('#0f172a')
            ax_l.set_facecolor('#1e293b')
            
            categories = ["white_win", "black_win", "draw"]
            x = np.arange(len(categories))
            w = 0.35
            
            ax_l.bar(x - w/2, [ref_dist.get(c, 0.0) for c in categories], w, label='Reference (Baseline)', color='#38bdf8')
            ax_l.bar(x + w/2, [cur_dist.get(c, 0.0) for c in categories], w, label='Current Production', color='#f87171')
            
            ax_l.set_xticks(x)
            ax_l.set_xticklabels(categories, color="#94a3b8")
            ax_l.tick_params(colors="#94a3b8")
            ax_l.legend(facecolor='#1e293b', edgecolor='none', labelcolor='#e2e8f0')
            ax_l.set_title("Label Distribution Shift (Concept Shift)", color="#e2e8f0", fontsize=10)
            
            plt.tight_layout()
            st.pyplot(fig_l)
            
            # Print KS & PSI results table
            st.markdown("**Feature Drift Metrics Table**")
            drift_rows = []
            for feat, metrics in latest["feature_drift"].items():
                drift_rows.append({
                    "Feature": feat,
                    "KS p-value": f"{metrics['ks_p_value']:.4f}",
                    "PSI Score": f"{metrics['psi']:.4f}",
                    "Drifted Status": "🚨 Drifted" if metrics['drift_detected'] else "✅ Stable"
                })
            st.table(pd.DataFrame(drift_rows))
        else:
            st.info("No drift analysis history logged yet.Skews batches on left panel to generate drift events!")

# ==================== TAB 6: ONLINE LEARNING ====================
with tab_online:
    st.markdown("### 🔄 Incremental / Online Learning loop")
    st.markdown("Streams incoming games, warm-starts the champion model's classifier weights, and pushes a new model version to Staging.")
    
    col_o1, col_o2 = st.columns([1, 2])
    with col_o1:
        st.markdown("#### Update Model on Live Stream")
        st.markdown("Simulate new chess matches arriving from game servers. Trigger warm-start updating on the champion:")
        
        btn_update = st.button("Trigger Incremental Retrain", use_container_width=True)
        if btn_update:
            with st.spinner("Loading production model, fitting batch, incrementing version..."):
                if os.path.exists(processed_path):
                    ref_df = pd.read_csv(processed_path)
                    # Pull standard sample representing new stream
                    batch = ref_df.sample(150, random_state=999)
                    
                    run_id, updated_acc = learner.incremental_update(batch)
                    st.success(f"Updated champion model registered in MLflow! (Test accuracy: {updated_acc:.4f})")
                    st.rerun()
                else:
                    st.error("Feature store is empty. Please run seed generator first.")
                    
    with col_o2:
        st.markdown("#### Performance Lineage Chart")
        # Visualizing MLflow version performance histories
        meta_list = registry.list_registered_models_metadata("chess-winner-predictor")
        if meta_list:
            versions = []
            accuracies = []
            for mv in meta_list:
                run_metrics = mv["run_info"].get("metrics", {})
                acc = run_metrics.get("accuracy") or run_metrics.get("batch_accuracy_post_update")
                if acc:
                    versions.append(f"v{mv['version']}")
                    accuracies.append(acc)
                    
            if len(accuracies) > 1:
                fig_o, ax_o = plt.subplots(figsize=(8, 4))
                fig_o.patch.set_facecolor('#0f172a')
                ax_o.set_facecolor('#1e293b')
                
                ax_o.plot(versions, accuracies, marker='o', linestyle='-', color='#34d399', linewidth=2.5, markersize=8)
                ax_o.set_title("Model Version Performance Progress Trend", color="#e2e8f0", fontsize=12)
                ax_o.set_ylim(0.4, 1.05)
                ax_o.tick_params(colors="#94a3b8")
                ax_o.set_ylabel("Validation Accuracy", color="#e2e8f0")
                ax_o.grid(color='rgba(255,255,255,0.05)', linestyle='--')
                
                plt.tight_layout()
                st.pyplot(fig_o)
            else:
                st.info("Run incremental retrain multiple times to see the version progress trend!")
        else:
            st.info("No registered models in MLflow database.")

# ==================== TAB 7: LIVE WINNER PREDICTOR ====================
with tab_live:
    st.markdown("### 🔮 Live Lichess Game Winner Predictor")
    st.markdown("Enter any live active game URL or ID from Lichess. The system fetches moves via Lichess export API, engineers features, and scores the probabilities.")
    
    col_l1, col_l2 = st.columns([1, 2])
    with col_l1:
        st.markdown("#### Live Ingestion")
        game_id_input = st.text_input("Lichess Game URL or ID", placeholder="https://lichess.org/R79dF9WJ or R79dF9WJ")
        btn_predict_live = st.button("Fetch Game & Predict Winner", use_container_width=True)
        
        st.markdown("---")
        st.markdown("💡 **Sample Active or Completed Game IDs**:")
        st.markdown("You can enter raw IDs like:")
        st.code("WkC9FzXp")
        st.code("QzD4fGHt")
        st.markdown("(If no ID, we will run inference on a high-fidelity chess state mock game)")
        
    with col_l2:
        if btn_predict_live:
            # Parse game ID from URL or text
            game_id = game_id_input.split("/")[-1].strip()
            
            with st.spinner("Querying Lichess Game details and running move heuristics..."):
                headers = {"Accept": "application/x-chess-pgn"}
                pgn_text = None
                
                if game_id:
                    url = f"https://lichess.org/game/export/{game_id}"
                    try:
                        resp = requests.get(url, headers=headers, timeout=10)
                        if resp.status_code == 200:
                            pgn_text = resp.text
                            st.success(f"Successfully fetched live Lichess PGN game ID: {game_id}!")
                        else:
                            st.warning(f"Lichess API returned status {resp.status_code}. Using local mockup.")
                    except Exception as e:
                        st.warning(f"Network error contacting Lichess API: {e}. Using local mockup.")
                        
                # Fallback to Mockup game if empty or failed
                if not pgn_text:
                    st.info("Running prediction on a high-fidelity chess state Mockup.")
                    # Select a grandmaster-like state
                    pgn_text = """[Event "Elite GM Tournament"]
[Site "https://lichess.org/mockupgame"]
[Date "2026.05.20"]
[White "Carlsen, Magnus"]
[Black "Nakamura, Hikaru"]
[Result "1-0"]
[WhiteElo "2882"]
[BlackElo "2875"]
[ECO "B90"]
[Opening "Sicilian Defense: Najdorf"]
[TimeControl "180+2"]

1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. h3 e5 7. Nde2 h5 8. g3 Be7 9. Bg2 O-O 10. O-O Nbd7 11. a4 b6 12. Be3 Bb7 13. Qd2 Rc8 14. Rfd1 Qc7 15. Rac1 Rfe8 16. b3 Qb8 17. Qd3 Nc5 18. Bxc5 Rxc5 19. Nd5 Nxd5 20. exd5 Rec8 21. c4 Bg5 22. f4 exf4 23. Nxf4 Bxf4 24. gxf4 Qc7 25. Re1 b5 26. axb5 axb5 27. Re4 bxc4 28. Rexc4 Qb6 29. Kh2 Ba6 30. Rxc5 Rxc5 31. Qd2 Rxc1 32. Qxc1 Qxb3 33. Qc6 Bf1 34. Qe8+ Kh7 35. Be4+ g6 36. Qxf7+ Kh8 37. Qf6+ Kg8 38. Qxg6+ Kf8 39. Qxd6+ Kg7 40. Qe7+ Kg8 41. Bh7+ Kh8 42. Be4 Qxh3+ 43. Kg1 Qg3+ 44. Kxf1 Qxf4+ 45. Ke2 Qg4+ 46. Kd3 Qg3+ 47. Kc4 Qg7 1-0"""
                
                # Parse the game PGN
                try:
                    game = chess.pgn.read_game(io.StringIO(pgn_text))
                    engineer = ChessFeatureEngineer()
                    features = engineer.extract_game_features(game)
                    
                    if features:
                        # Convert to DataFrame
                        df_inf = pd.DataFrame([features])
                        # Drop outcome target
                        if "outcome" in df_inf.columns:
                            df_inf = df_inf.drop(columns=["outcome"])
                            
                        # Load production champion model
                        prod_model, prod_ver = registry.get_production_model("chess-winner-predictor")
                        
                        if prod_model is not None:
                            probs = prod_model.predict_proba(df_inf)[0]
                            prediction = prod_model.predict(df_inf)[0]
                            
                            # Classes order mapping: standard outcome mappings
                            # Let's see the order. Since we trained on outcome strings, classes are sorted alphabetically:
                            # 'black_win' (0), 'draw' (1), 'white_win' (2)
                            classes = prod_model.classes_
                            prob_dict = {classes[idx]: float(probs[idx]) for idx in range(len(classes))}
                            
                            w_win_pct = prob_dict.get("white_win", 0.0) * 100
                            b_win_pct = prob_dict.get("black_win", 0.0) * 100
                            draw_pct = prob_dict.get("draw", 0.0) * 100
                            
                            # Render beautiful prediction progress card
                            prediction_labels = {
                                "white_win": "White Wins (1-0)",
                                "black_win": "Black Wins (0-1)",
                                "draw": "Draw (1/2-1/2)"
                            }
                            
                            st.markdown(f"""
                            <div class="stCard" style="background: rgba(30, 41, 59, 0.8); border: 2px solid rgba(56, 189, 248, 0.4);">
                                <h3 style="margin-top:0; color: #fff;">🔮 Winner Probability Analysis</h3>
                                <p style="font-size:14px; color:#94a3b8; margin-top:-5px;">Loaded champion version: <strong>v{prod_ver}</strong></p>
                                
                                <div style="margin: 15px 0;">
                                    <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
                                        <span style="font-weight:600; color:#fff;">⬜ White Win Probability</span>
                                        <span class="highlight-blue">{w_win_pct:.1f}%</span>
                                    </div>
                                    <div style="background-color:rgba(255,255,255,0.05); border-radius:10px; height:12px;">
                                        <div style="background-color:#38bdf8; border-radius:10px; height:100%; width:{w_win_pct}%;"></div>
                                    </div>
                                </div>
                                
                                <div style="margin: 15px 0;">
                                    <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
                                        <span style="font-weight:600; color:#fff;">⬛ Black Win Probability</span>
                                        <span class="highlight-purple">{b_win_pct:.1f}%</span>
                                    </div>
                                    <div style="background-color:rgba(255,255,255,0.05); border-radius:10px; height:12px;">
                                        <div style="background-color:#a78bfa; border-radius:10px; height:100%; width:{b_win_pct}%;"></div>
                                    </div>
                                </div>
                                
                                <div style="margin: 15px 0;">
                                    <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
                                        <span style="font-weight:600; color:#fff;">🤝 Draw Probability</span>
                                        <span class="highlight-green">{draw_pct:.1f}%</span>
                                    </div>
                                    <div style="background-color:rgba(255,255,255,0.05); border-radius:10px; height:12px;">
                                        <div style="background-color:#34d399; border-radius:10px; height:100%; width:{draw_pct}%;"></div>
                                    </div>
                                </div>
                                
                                <div style="margin-top:20px; border-top: 1px solid rgba(255,255,255,0.1); padding-top:15px; display:flex; justify-content:space-between; align-items:center;">
                                    <span style="font-weight:600; color:#94a3b8;">Predicted Outcome:</span>
                                    <span style="background-color: rgba(56, 189, 248, 0.15); color: #38bdf8; padding: 6px 14px; border-radius: 20px; font-weight: bold; font-size:16px; border:1px solid #38bdf8;">
                                        {prediction_labels[prediction]}
                                    </span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Show extracted game features
                            with st.expander("Show Extracted Features Underlying Inference"):
                                st.json(features)
                        else:
                            st.error("No active 'Production' model in Model Registry database! Execute benchmarking first to register one.")
                except Exception as ex:
                    st.error(f"Error parsing game PGN or running inference: {ex}")
