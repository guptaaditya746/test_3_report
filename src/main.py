import yaml
import pandas as pd
import time
import os
from datetime import datetime
from pathlib import Path
import importlib
import inspect
import numpy as np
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


def run_experiment(config_path="configs/config.yaml"):
    """
    Main function to run the entire counterfactual generation experiment.
    """
    print("--- 🔬 Starting New Experiment ---")

    # Dynamically load adapters
    ADAPTER_MAP = load_adapters()
    print(f"Discovered adapters: {list(ADAPTER_MAP.keys())}")

    # 1. Load Configuration
    print(f"Loading config from {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Check if the config file is empty or invalid
    if config is None:
        print(f"ERROR: The config file at '{config_path}' is empty or invalid.")
        print("Please populate it with the required experiment settings and try again.")
        return

    # 2. Initialize DataManager
    print(f"Loading data from {config['data_path']}...")
    data_manager = DataManager(
        data_dir=Path(config["data_path"]), config_path=Path(config_path)
    )
    # Call the main method to get the environment bundle
    env = data_manager.load_environment()

    # Now access items from the returned dictionary
    print(f"  - Model Threshold: {env['threshold']:.4f}")

    # 3. Prepare for results
    all_results = []
    results_path = config["results_path"]
    print(f"Results will be saved to {results_path}")

    # 4. --- Start Experiment Loops ---
    for method_name in config["methods_to_run"]:
        print(f"\n--- Running Method: {method_name.upper()} ---")

        adapter_class = ADAPTER_MAP.get(method_name)
        if adapter_class is None:
            print(
                f"Warning: Adapter for '{method_name}' not found in ADAPTER_MAP. Skipping."
            )
            continue

        # Initialize the adapter
        adapter = adapter_class(env)

        for anomaly_index in config["anomaly_indices"]:
            print(f"  - Explaining anomaly index: {anomaly_index}")

            try:
                # Get the raw anomaly data
                raw_query = env["x_test"][anomaly_index]

                # Get method-specific params from config
                params = config["method_params"].get(method_name, {})
                n_cfs = config["n_cfs_to_generate"]

                # --- 5. Run the Adapter ---
                start_time = time.time()
                raw_cfs = adapter.generate(raw_query, n_cfs, **params)
                runtime = time.time() - start_time

                print(f"    ...generated {len(raw_cfs)} CFs of shape {raw_cfs.shape} in {runtime:.2f}s")

                # --- 6. Calculate Metrics ---
                # Log the raw scores for debugging validity
                if raw_cfs.size > 0:
                    scores = env['model'].decision_function(env['scaler'].transform(raw_cfs))
                    print(f"    ...CF Anomaly Scores (threshold is {env['threshold']:.4f}): {np.round(scores, 4)}")
                else:
                    print("    ...No CFs generated, skipping score calculation.")

                validity = metrics.calculate_validity(
                    env["model"], env["scaler"], env["threshold"], raw_cfs
                )
                proximity = metrics.calculate_proximity(raw_query, raw_cfs)
                sparsity = metrics.calculate_sparsity(raw_query, raw_cfs)
                
                print(
                    f"    ...[bold]Result[/bold]: Validity: {validity*100:.1f}% | Proximity: {proximity:.4f} | Sparsity: {sparsity:.2f}"
                )

                # --- 7. Store Result ---
                result = {
                    "timestamp": datetime.now().isoformat(),
                    "method": method_name,
                    "anomaly_id": anomaly_index,
                    "n_cfs_generated": len(raw_cfs),
                    "validity": validity,
                    "proximity": proximity,
                    "sparsity": sparsity,
                    "runtime": runtime,
                }
                all_results.append(result)

            except Exception as e:
                print(
                    f"  - ERROR generating CF for anomaly {anomaly_index} with {method_name}."
                )
                print(f"    Error: {e}")
                # Log error and continue to the next run
                all_results.append(
                    {
                        "timestamp": datetime.now().isoformat(),
                        "method": method_name,
                        "anomaly_id": anomaly_index,
                        "error": str(e),
                    }
                )

    # --- 8. Save All Results ---
    if not all_results:
        print("No results generated. Exiting.")
        return

    print("\n--- ✅ Experiment Complete ---")
    df = pd.DataFrame(all_results)

    # Create results directory if it doesn't exist
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    # Save to CSV
    df.to_csv(results_path, index=False)
    print(f"All results saved to {results_path}")
    print("\n--- Final Summary (mean values) ---")

    # Only calculate summary if there are successful runs (i.e., validity column exists)
    if "validity" in df.columns:
        print(
            df.groupby("method")[
                ["validity", "proximity", "sparsity", "runtime"]
            ].mean()
        )
    else:
        print("No successful runs to summarize. All runs resulted in an error.")


if __name__ == "__main__":
    run_experiment()
