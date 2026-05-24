import os
import yaml
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

# Imbalanced-learn Pipeline for CV-safe balancing techniques
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class ChessModelFactory:
    @staticmethod
    def get_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
        """
        Creates a ColumnTransformer preprocessor with standard scaling for numbers
        and one-hot encoding for categories (handling unknown values gracefully).
        """
        num_transformer = ImbPipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        cat_transformer = ImbPipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='A00')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, numeric_features),
                ('cat', cat_transformer, categorical_features)
            ],
            remainder='drop'
        )
        return preprocessor

    @staticmethod
    def create_pipeline(
        model_type: str,
        numeric_features: List[str],
        categorical_features: List[str],
        balancing_method: str = "none",
        random_state: int = 42
    ) -> ImbPipeline:
        """
        Creates a complete imbalanced-learn Pipeline including scaling, 
        one-hot encoding, balancing (SMOTE/ROS), and the classifier.
        """
        # 1. Define preprocessor
        preprocessor = ChessModelFactory.get_preprocessor(numeric_features, categorical_features)
        
        # 2. Define balancing step
        steps = [('preprocessor', preprocessor)]
        
        if balancing_method == "random_oversample":
            steps.append(('balancer', RandomOverSampler(random_state=random_state)))
        elif balancing_method == "smote":
            steps.append(('balancer', SMOTE(random_state=random_state)))
            
        # 3. Define model with optional internal class weighting
        if model_type == "logistic_regression":
            model_class_weight = "balanced" if balancing_method == "class_weight" else None
            model = LogisticRegression(
                multi_class="multinomial",
                max_iter=1000,
                class_weight=model_class_weight,
                random_state=random_state
            )
        elif model_type == "random_forest":
            model_class_weight = "balanced" if balancing_method == "class_weight" else None
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                class_weight=model_class_weight,
                random_state=random_state,
                n_jobs=-1
            )
        elif model_type == "lightgbm":
            # In LightGBM, we can set class_weight="balanced"
            model_class_weight = "balanced" if balancing_method == "class_weight" else None
            model = LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.05,
                class_weight=model_class_weight,
                random_state=random_state,
                verbosity=-1,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        steps.append(('classifier', model))
        
        # Assemble imbalanced-learn Pipeline
        pipeline = ImbPipeline(steps=steps)
        return pipeline

if __name__ == "__main__":
    num_cols = ["white_rating", "black_rating", "rating_diff"]
    cat_cols = ["opening_eco"]
    pipeline = ChessModelFactory.create_pipeline("lightgbm", num_cols, cat_cols, balancing_method="smote")
    print("Preprocessors, balancing, and model pipelines instantiated successfully.")
