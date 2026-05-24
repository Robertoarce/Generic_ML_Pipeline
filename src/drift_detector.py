import os
import json
import yaml
import datetime
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chisquare
from typing import List, Dict, Any, Tuple

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class ChessDriftDetector:
    def __init__(self, reference_path: str = None, drift_log_path: str = None):
        self.reference_path = reference_path or CONFIG["data"]["processed_data_path"]
        self.drift_log_path = drift_log_path or CONFIG["data"]["drift_log_path"]
        
    def calculate_psi(self, reference: np.ndarray, current: np.ndarray, num_buckets: int = 10) -> float:
        """
        Calculates the Population Stability Index (PSI) between reference and current feature distributions.
        """
        # Remove NaNs
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) == 0 or len(current) == 0:
            return 0.0
            
        # Determine bucket quantiles based on reference data
        percentiles = np.linspace(0, 100, num_buckets + 1)
        buckets = np.percentile(reference, percentiles)
        buckets[0] = -np.inf
        buckets[-1] = np.inf
        
        # Calculate counts in each bucket
        ref_counts, _ = np.histogram(reference, bins=buckets)
        cur_counts, _ = np.histogram(current, bins=buckets)
        
        # Convert to percentages
        ref_pcts = ref_counts / len(reference)
        cur_pcts = cur_counts / len(current)
        
        # Handle zero divisions gracefully (add tiny epsilon)
        eps = 1e-4
        ref_pcts = np.where(ref_pcts == 0, eps, ref_pcts)
        cur_pcts = np.where(cur_pcts == 0, eps, cur_pcts)
        
        # Compute PSI
        psi_value = np.sum((cur_pcts - ref_pcts) * np.log(cur_pcts / ref_pcts))
        return float(psi_value)

    def detect_drift(self, current_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Performs Feature Drift (KS-test, PSI) and Concept Drift (Chi-Square label check) 
        comparing incoming dataframe vs the stored Reference Baseline.
        """
        if not os.path.exists(self.reference_path):
            raise FileNotFoundError(f"Reference data for drift check not found at: {self.reference_path}")
            
        ref_df = pd.read_csv(self.reference_path)
        
        # Ensure we have common features
        features_to_check = [
            "white_rating", "black_rating", "rating_diff",
            "time_control_base", "time_control_increment",
            "material_balance_move_10", "material_balance_move_20", "material_balance_move_30",
            "castling_diff", "checks_diff", "avg_move_time_diff", "game_length_moves"
        ]
        
        # Intersect with what's present in both dataframes
        features_to_check = [f for f in features_to_check if f in ref_df.columns and f in current_df.columns]
        
        feature_metrics = {}
        overall_drift_detected = False
        
        # 1. Feature Drift Calculation
        for f in features_to_check:
            ref_feat = ref_df[f].values
            cur_feat = current_df[f].values
            
            # Kolmogorov-Smirnov Test
            ks_stat, p_value = ks_2samp(ref_feat, cur_feat)
            
            # PSI Calculation
            psi_val = self.calculate_psi(ref_feat, cur_feat)
            
            # Flag drift if PSI > 0.25 OR KS p-value < 0.01 (extremely significant)
            drifted = bool(psi_val >= 0.25 or p_value < 0.01)
            if drifted:
                overall_drift_detected = True
                
            feature_metrics[f] = {
                "ks_p_value": float(p_value),
                "ks_statistic": float(ks_stat),
                "psi": psi_val,
                "drift_detected": drifted
            }
            
        # 2. Concept/Label Drift Calculation
        label_metrics = {}
        if "outcome" in ref_df.columns and "outcome" in current_df.columns:
            ref_outcome_pct = ref_df["outcome"].value_counts(normalize=True).to_dict()
            cur_outcome_pct = current_df["outcome"].value_counts(normalize=True).to_dict()
            
            # Chi-Square Test to check distribution shifts
            outcomes = ["white_win", "black_win", "draw"]
            ref_counts = []
            cur_counts = []
            
            for o in outcomes:
                ref_counts.append(ref_df["outcome"].value_counts().get(o, 0))
                # Expected counts under null hypothesis (reference distribution) applied to current dataset size
                cur_counts.append(current_df["outcome"].value_counts().get(o, 0))
                
            # Perform Chi-Square Goodness-of-Fit
            total_current = sum(cur_counts)
            expected_counts = [ref_outcome_pct.get(o, 0.0) * total_current for o in outcomes]
            
            # Avoid divide-by-zeros
            expected_counts = [max(1.0, e) for e in expected_counts]
            
            try:
                chi2_stat, chi2_p = chisquare(f_obs=cur_counts, f_exp=expected_counts)
            except Exception:
                chi2_stat, chi2_p = 0.0, 1.0
                
            label_drift = bool(chi2_p < 0.05)
            if label_drift:
                overall_drift_detected = True
                
            label_metrics = {
                "chi2_p_value": float(chi2_p),
                "reference_distribution": ref_outcome_pct,
                "current_distribution": cur_outcome_pct,
                "drift_detected": label_drift
            }
            
        # Assemble overall report
        report = {
            "timestamp": datetime.datetime.now().isoformat(),
            "reference_size": len(ref_df),
            "current_size": len(current_df),
            "overall_drift_detected": overall_drift_detected,
            "feature_drift": feature_metrics,
            "label_drift": label_metrics
        }
        
        # Log to local history store
        self.save_drift_report(report)
        return report

    def save_drift_report(self, report: Dict[str, Any]):
        """
        Saves the drift report to a JSON log file.
        """
        os.makedirs(os.path.dirname(self.drift_log_path), exist_ok=True)
        
        history = []
        if os.path.exists(self.drift_log_path):
            try:
                with open(self.drift_log_path, "r") as f:
                    history = json.load(f)
            except Exception:
                pass
                
        history.append(report)
        
        # Keep only last 50 checks to prevent overflow
        history = history[-50:]
        
        with open(self.drift_log_path, "w") as f:
            json.dump(history, f, indent=2)
            
        print(f"Drift report logged. Overall drift detected: {report['overall_drift_detected']}")

    def get_drift_history(self) -> List[Dict[str, Any]]:
        """
        Retrieves the logged drift check history.
        """
        if not os.path.exists(self.drift_log_path):
            return []
        try:
            with open(self.drift_log_path, "r") as f:
                return json.load(f)
        except Exception:
            return []

if __name__ == "__main__":
    detector = ChessDriftDetector()
    print("Drift Detector instantiated.")
