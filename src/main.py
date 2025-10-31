import yaml
import pandas as pd
import time
import numpy as np
import os
from datetime import datetime
from pathlib import Path
import importlib
import inspect
import mlflow
# Import the core components
from data_loader import DataManager ## (what assumptions are taken, threshold )
import metrics # WHAT ARE ITS LIMITTATIONS : proximity, sparsity, validity, robustness , diversity, novelty, coverage, stability, cost, latency, explainability, fairness , actionability , plausibility,  feasibility, consistency, utility, completeness, redundancy , significance , coherence, divergence, informativeness, representativeness, reliability, sensitivity, specificity, accuracy.
from base_method import BaseCounterfactualMethod


# --- The "Method Map" ---
def load_adapters(adapter_dir="src/adapters"):
    """Dynamically loads all adapter classes from the adapters directory."""
    ADAPTER_MAP = {}
    adapter_files = [f for f in os.listdir(adapter_dir) if f.endswith("_adapter.py")]

    for file in adapter_files:
        module_name = file[:-3]  # remove .py
        # Convert file path to Python module path
        module_path = f"adapters.{module_name}"

        module = importlib.import_module(module_path)

        for name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BaseCounterfactualMethod)
                and obj is not BaseCounterfactualMethod
            ):
                # Assumes method name is 'eace' from 'EaceAdapter'
                method_key = name.replace("Adapter", "").lower()
                ADAPTER_MAP[method_key] = obj
    return ADAPTER_MAP

def log_experiment_config(config):
    config_str = yaml.dump(config)
    config_path = Path("tmp") / "config.yaml"
    config_path.parent.mkdir(exist_ok=True, parents=True)
    with open(config_path, "w") as f:
        f.write(config_str)
    mlflow.log_artifact(str(config_path), artifact_path="config")
    config_path.unlink()  # cleanup

def run_experiment(config_path="configs/config.yaml"):
    """
    Main function to run the entire counterfactual generation experiment.
    """
    print("--- 🔬 Starting New Experiment ---")

    # 1. Load Configuration
    print(f"Loading config from {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        print(f"ERROR: The config file at '{config_path}' is empty or invalid.")
        return

    # 2. Setup MLflow
    mlflow_config = config.get('mlflow', {})
    mlflow.set_tracking_uri(mlflow_config.get('tracking_uri', 'mlruns'))
    start_time = time.time()
  

    mlflow.set_experiment(mlflow_config.get('experiment_name', 'Default_CF_Experiment'))
    print(f"MLflow tracking URI set to: {mlflow.get_tracking_uri()}")
    # The previous line was too complex and failed when no run was active.
    print(f"MLflow experiment set to: '{mlflow_config.get('experiment_name', 'Default_CF_Experiment')}'")

    # 3. Dynamically load adapters
    ADAPTER_MAP = load_adapters()
    print(f"Discovered adapters: {list(ADAPTER_MAP.keys())}")

    # 4. Initialize DataManager
    data_manager = DataManager(config)

    # Start top-level MLflow run grouping all experiments
    with mlflow.start_run(run_name="full_experiment", nested=False) as main_run:
        mlflow.log_param("config_path", config_path)
        log_experiment_config(config)

        for dataset_name in config["datasets_to_run"]:
            env = data_manager.load_environment_for_dataset(dataset_name)

            for method_name in config["methods_to_run"]:
                adapter_class = ADAPTER_MAP.get(method_name)
                if adapter_class is None:
                    print(f"Warning: Adapter for '{method_name}' not found. Skipping.")
                    continue

                adapter = adapter_class(env)
                method_params = config["method_params"].get(method_name, {})
                mlflow.log_params({f"{method_name}_{k}": v for k, v in method_params.items()})

                for anomaly_index in config["anomaly_indices"]:
                    run_name = f"{method_name}_{dataset_name}_anomaly_{anomaly_index}"
                    with mlflow.start_run(run_name=run_name, nested=True) as run:
                        try:
                            mlflow.set_tag("dataset", dataset_name)
                            mlflow.set_tag("method", method_name)
                            mlflow.log_param("anomaly_index", anomaly_index)
                            mlflow.set_tag("threshold", "95th_percentile")

                            raw_query = env["x_test"][anomaly_index]
                            n_cfs = config.get("n_cfs_to_generate", 5)
                            raw_cfs = adapter.generate(
                                raw_query=raw_query,
                                n_cfs=n_cfs,
                                mlflow_run_id=run.info.run_id,
                                dataset_name=dataset_name,
                                **method_params
                            )

                            validity = metrics.calculate_validity(env["model"], env["scaler"], env["threshold"], raw_cfs)
                            proximity = metrics.calculate_proximity(raw_query, raw_cfs)
                            sparsity = metrics.calculate_sparsity(raw_query, raw_cfs)
                            mlflow.log_metric("validity", validity)
                            mlflow.log_metric("proximity", proximity)
                            mlflow.log_metric("sparsity", sparsity)
                            print(f"    Result: Validity: {validity*100:.1f}% | Proximity: {proximity:.4f} | Sparsity: {sparsity:.2f}")

                            # Log artifacts: queries and CFs
                            temp_dir = Path("tmp") / run.info.run_id
                            temp_dir.mkdir(exist_ok=True)
                            np.save(temp_dir / "query.npy", raw_query)
                            np.save(temp_dir / "counterfactuals.npy", raw_cfs)
                            mlflow.log_artifacts(str(temp_dir), artifact_path="data")

                            # Cleanup temp files
                            for file in temp_dir.glob("*"):
                                file.unlink()
                            temp_dir.rmdir()

                        except Exception as e:
                            mlflow.set_tag("status", "FAILED")
                            mlflow.log_param("error_message", str(e))
                            print(f"Error during run {run_name}: {e}")

        print("\n--- ✅ Experiment Complete ---")
        print(f"View results with: mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")

if __name__ == "__main__":
    run_experiment()
