import os
import yaml
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
from mlflow.client import MlflowClient
from typing import List, Dict, Any, Tuple

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

# Configure MLflow
mlflow.set_tracking_uri(CONFIG["mlflow"]["tracking_uri"])
mlflow.set_experiment(CONFIG["mlflow"]["experiment_name"])

class ChessModelRegistry:
    def __init__(self):
        self.client = MlflowClient()
        self.experiment_name = CONFIG["mlflow"]["experiment_name"]
        
    def get_experiment_id(self) -> str:
        """
        Retrieves the MLflow experiment ID, creating it if it doesn't exist.
        """
        exp = mlflow.get_experiment_by_name(self.experiment_name)
        if exp is None:
            return mlflow.create_experiment(self.experiment_name)
        return exp.experiment_id

    def register_run_model(self, run_id: str, model_name: str) -> Any:
        """
        Registers a logged model from an MLflow run in the Model Registry.
        """
        print(f"Registering model from run '{run_id}' under registered name '{model_name}'...")
        model_uri = f"runs:/{run_id}/model"
        
        try:
            model_details = mlflow.register_model(model_uri=model_uri, name=model_name)
            print(f"Successfully registered model '{model_name}' Version {model_details.version}.")
            return model_details
        except Exception as e:
            print(f"Failed to register model: {e}")
            raise e

    def transition_model_stage(self, model_name: str, version: int, stage: str, archive_existing: bool = True) -> Any:
        """
        Transitions a registered model version's stage (Staging, Production, Archived).
        """
        print(f"Transitioning model '{model_name}' Version {version} to stage '{stage}'...")
        try:
            model_details = self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing
            )
            print(f"Transition complete. Current stage is '{model_details.current_stage}'.")
            return model_details
        except Exception as e:
            print(f"Error transitioning model stage: {e}")
            raise e

    def get_production_model(self, model_name: str) -> Tuple[Any, int]:
        """
        Retrieves and loads the active Production model from the MLflow Model Registry.
        Returns a tuple of (loaded_model, version).
        """
        print(f"Fetching latest 'Production' model for name '{model_name}'...")
        try:
            versions = self.client.get_latest_versions(model_name, stages=["Production"])
            if not versions:
                # If no production model, fall back to Staging or latest version
                print("No active 'Production' model found. Checking 'Staging'...")
                versions = self.client.get_latest_versions(model_name, stages=["Staging"])
                if not versions:
                    # Fall back to any registered version
                    print("No active 'Staging' model found. Checking all registered versions...")
                    versions = self.client.get_latest_versions(model_name, stages=["None"])
                    if not versions:
                        raise ValueError(f"No registered model versions found for '{model_name}'.")
            
            prod_version = versions[0]
            model_uri = f"models:/{model_name}/{prod_version.version}"
            print(f"Loading model from URI: {model_uri} (Version: {prod_version.version}, Stage: {prod_version.current_stage})")
            
            # Load the scikit-learn model
            loaded_model = mlflow.sklearn.load_model(model_uri)
            return loaded_model, int(prod_version.version)
            
        except Exception as e:
            print(f"Failed to load production model: {e}")
            # If tracking database or model is empty, return None, None gracefully
            return None, None

    def list_registered_models_metadata(self, model_name: str) -> List[Dict[str, Any]]:
        """
        Returns a clean list of dictionary metadata for all registered versions of a model.
        """
        models_meta = []
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            for mv in versions:
                # Get metrics/parameters from the corresponding run if available
                run_info = {}
                try:
                    run = self.client.get_run(mv.run_id)
                    run_info = {
                        "metrics": run.data.metrics,
                        "params": run.data.params,
                        "status": run.info.status,
                        "start_time": run.info.start_time
                    }
                except Exception:
                    pass
                    
                models_meta.append({
                    "version": mv.version,
                    "stage": mv.current_stage,
                    "run_id": mv.run_id,
                    "creation_timestamp": mv.creation_timestamp,
                    "last_updated_timestamp": mv.last_updated_timestamp,
                    "description": mv.description,
                    "run_info": run_info
                })
        except Exception as e:
            print(f"Error searching model versions in registry: {e}")
            
        return models_meta

if __name__ == "__main__":
    registry = ChessModelRegistry()
    print("MLflow Registry client initialized successfully.")
    # Check experiment id
    exp_id = registry.get_experiment_id()
    print(f"Experiment Name: {registry.experiment_name}, ID: {exp_id}")
