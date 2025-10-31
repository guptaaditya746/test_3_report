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
import logging
from contextlib import contextmanager

# Import the core components
from data_loader import DataManager
import metrics
from base_method import BaseCounterfactualMethod

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# --- Helper Functions for MLflow Tracking ---


class ExperimentTimer:
    """Context manager for timing and logging execution durations"""

    def __init__(self, name, run_id=None):
        self.name = name
        self.run_id = run_id
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"⏱️  Starting: {self.name}")
        return self

    def __exit__(self, *args):
        duration = time.time() - self.start_time
        logger.info(f"✅ Completed: {self.name} ({duration:.2f}s)")

        if self.run_id:

            mlflow.log_metric(f"{self.name}_duration_seconds", duration)


def log_system_info():
    """Log system information for reproducibility"""
    import platform
    import psutil

    system_info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": psutil.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }

    mlflow.log_params({f"system_{k}": v for k, v in system_info.items()})
    logger.info(
        f"💻 System: {platform.platform()}, CPUs: {system_info['cpu_count']}, RAM: {system_info['memory_gb']}GB"
    )


def log_dataset_info(env, dataset_name, run_id):
    """Log comprehensive dataset information"""

    dataset_info = {
        "dataset_name": dataset_name,
        "threshold_value": env.get("threshold", "N/A"),
        "model_type": (
            type(env.get("model", None)).__name__
            if env.get("model") is not None
            else "Unknown"
        ),
    }

    mlflow.log_params(dataset_info)
    # logger.info(f"📊 Dataset: {dataset_name} | Train: {dataset_info['n_train_samples']} | Test: {dataset_info['n_test_samples']} | Features: {dataset_info['n_features']}")


def log_comprehensive_metrics(
    env, raw_query, raw_cfs, method_name, anomaly_index, run_id
):
    """Calculate and log all available metrics"""

    metrics_dict = {}

    # Core metrics
    with ExperimentTimer("validity_calculation"):
        validity = metrics.calculate_validity(
            env["model"], env["scaler"], env["threshold"], raw_cfs
        )
        metrics_dict["validity"] = validity
        metrics_dict["n_valid_cfs"] = int(validity * len(raw_cfs))

    with ExperimentTimer("proximity_calculation"):
        proximity = metrics.calculate_proximity(raw_query, raw_cfs)
        metrics_dict["proximity"] = proximity

    with ExperimentTimer("sparsity_calculation"):
        sparsity = metrics.calculate_sparsity(raw_query, raw_cfs)
        metrics_dict["sparsity"] = sparsity

    # Additional metrics if available
    try:
        if hasattr(metrics, "calculate_diversity"):
            diversity = metrics.calculate_diversity(raw_cfs)
            metrics_dict["diversity"] = diversity
    except Exception as e:
        logger.warning(f"Could not calculate diversity: {e}")

    try:
        if hasattr(metrics, "calculate_robustness"):
            robustness = metrics.calculate_robustness(
                env["model"], env["scaler"], raw_cfs
            )
            metrics_dict["robustness"] = robustness
    except Exception as e:
        logger.warning(f"Could not calculate robustness: {e}")

    # Log all metrics
    mlflow.log_metrics(metrics_dict)

    # Log summary statistics
    cf_stats = {
        "n_cfs_generated": len(raw_cfs),
        "cf_mean_value": float(np.mean(raw_cfs)) if len(raw_cfs) > 0 else 0,
        "cf_std_value": float(np.std(raw_cfs)) if len(raw_cfs) > 0 else 0,
    }
    mlflow.log_metrics(cf_stats)

    logger.info(
        f"📈 Metrics - Validity: {validity*100:.1f}% | Proximity: {proximity:.4f} | Sparsity: {sparsity:.2f} | Valid CFs: {metrics_dict['n_valid_cfs']}/{len(raw_cfs)}"
    )

    return metrics_dict


def save_artifacts_structured(
    run_id, raw_query, raw_cfs, env, method_name, dataset_name, anomaly_index
):
    """Save artifacts with proper organization and metadata"""

    temp_dir = Path("tmp") / run_id
    temp_dir.mkdir(exist_ok=True, parents=True)

    try:
        # Save query and counterfactuals
        np.save(temp_dir / "query.npy", raw_query)
        np.save(temp_dir / "counterfactuals.npy", raw_cfs)

        # Save metadata
        metadata = {
            "method": method_name,
            "dataset": dataset_name,
            "anomaly_index": anomaly_index,
            "n_cfs": len(raw_cfs),
            "timestamp": datetime.now().isoformat(),
            "query_shape": raw_query.shape,
            "cfs_shape": raw_cfs.shape,
        }

        with open(temp_dir / "metadata.yaml", "w") as f:
            yaml.dump(metadata, f)

        # Log all artifacts
        mlflow.log_artifacts(str(temp_dir), artifact_path="outputs")
        logger.info(
            f"💾 Saved artifacts to MLflow (Query: {raw_query.shape}, CFs: {raw_cfs.shape})"
        )

    finally:
        # Cleanup
        for file in temp_dir.glob("*"):
            file.unlink()
        temp_dir.rmdir()


def log_heartbeat(run_id, message="alive"):
    """Log a heartbeat to show the process is still running"""

    mlflow.log_metric("heartbeat", time.time())
    mlflow.set_tag("status", message)


# --- The "Method Map" ---
def load_adapters(adapter_dir="src/adapters"):
    """Dynamically loads all adapter classes from the adapters directory"""
    ADAPTER_MAP = {}
    adapter_files = [f for f in os.listdir(adapter_dir) if f.endswith("_adapter.py")]

    logger.info(f"🔍 Scanning for adapters in: {adapter_dir}")

    for file in adapter_files:
        module_name = file[:-3]  # remove .py
        module_path = f"adapters.{module_name}"

        try:
            module = importlib.import_module(module_path)

            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseCounterfactualMethod)
                    and obj is not BaseCounterfactualMethod
                ):
                    method_key = name.replace("Adapter", "").lower()
                    ADAPTER_MAP[method_key] = obj
                    logger.info(f"  ✓ Loaded: {method_key} ({name})")
        except Exception as e:
            logger.error(f"  ✗ Failed to load {module_name}: {e}")

    return ADAPTER_MAP


def log_experiment_config(config, run_id):
    """Log the full experiment configuration"""

    config_str = yaml.dump(config, default_flow_style=False, sort_keys=False)
    config_path = Path("tmp") / "experiment_config.yaml"
    config_path.parent.mkdir(exist_ok=True, parents=True)

    with open(config_path, "w") as f:
        f.write(config_str)

    mlflow.log_artifact(str(config_path), artifact_path="config")
    config_path.unlink()

    # Log key config parameters
    mlflow.log_params(
        {
            "n_datasets": len(config.get("datasets_to_run", [])),
            "n_methods": len(config.get("methods_to_run", [])),
            "n_anomalies": len(config.get("anomaly_indices", [])),
            "n_cfs_per_run": config.get("n_cfs_to_generate", 5),
        }
    )


def run_single_counterfactual_experiment(
    adapter,
    env,
    method_name,
    method_params,
    dataset_name,
    anomaly_index,
    n_cfs,
    parent_run_id,
):
    """Run a single counterfactual generation experiment with comprehensive tracking"""

    run_name = f"{method_name}_{dataset_name}_anomaly_{anomaly_index}"

    with mlflow.start_run(run_name=run_name, nested=True) as run:
        run_start_time = time.time()

        try:
            # Set tags and basic params
            mlflow.set_tag("status", "running")
            mlflow.set_tag("dataset", dataset_name)
            mlflow.set_tag("method", method_name)
            mlflow.set_tag("threshold_method", "95th_percentile")
            mlflow.log_param("anomaly_index", anomaly_index)
            mlflow.log_param("n_cfs_requested", n_cfs)
            mlflow.log_metric("run_start_timestamp", run_start_time, step=0)

            # Log method parameters
            if method_params:
                mlflow.log_params(
                    {f"{method_name}_{k}": v for k, v in method_params.items()}
                )

            # Log dataset info
            log_dataset_info(env, dataset_name, run.info.run_id)

            # Get query
            raw_query = env["x_test"][anomaly_index]
            logger.info(f"\n{'='*60}")
            logger.info(f"🎯 Run: {run_name}")
            logger.info(f"   MLflow Run ID: {run.info.run_id}")
            logger.info(f"   Query shape: {raw_query.shape}")
            logger.info(f"{'='*60}")

            # Log heartbeat before generation
            log_heartbeat(run.info.run_id, "generating_counterfactuals")

            # Generate counterfactuals with timing
            with ExperimentTimer("counterfactual_generation", run.info.run_id):
                cf_gen_start = time.time()

                raw_cfs = adapter.generate(
                    raw_query=raw_query,
                    n_cfs=n_cfs,
                    mlflow_run_id=run.info.run_id,
                    dataset_name=dataset_name,
                    **method_params,
                )

                cf_gen_time = time.time() - cf_gen_start
                mlflow.log_metric("cf_generation_time", cf_gen_time)
                mlflow.log_metric(
                    "time_per_cf", cf_gen_time / n_cfs if n_cfs > 0 else 0
                )

            # Check if generation succeeded
            if raw_cfs is None or len(raw_cfs) == 0:
                logger.error(f"❌ No counterfactuals generated!")
                mlflow.set_tag("status", "FAILED_NO_CFS")
                mlflow.log_param("error_type", "no_counterfactuals_generated")
                return

            logger.info(f"✅ Generated {len(raw_cfs)} counterfactuals")

            # Calculate and log metrics
            log_heartbeat(run.info.run_id, "calculating_metrics")
            metrics_results = log_comprehensive_metrics(
                env, raw_query, raw_cfs, method_name, anomaly_index, run.info.run_id
            )

            # Save artifacts
            log_heartbeat(run.info.run_id, "saving_artifacts")
            save_artifacts_structured(
                run.info.run_id,
                raw_query,
                raw_cfs,
                env,
                method_name,
                dataset_name,
                anomaly_index,
            )

            # Log final timing
            total_run_time = time.time() - run_start_time
            mlflow.log_metric("total_run_time", total_run_time)
            mlflow.log_metric("run_end_timestamp", time.time())

            # Success
            mlflow.set_tag("status", "COMPLETED")
            logger.info(f"✅ Run completed successfully in {total_run_time:.2f}s")

        except Exception as e:
            logger.error(f"❌ Error during run {run_name}: {e}", exc_info=True)
            mlflow.set_tag("status", "FAILED")
            mlflow.set_tag("error_type", type(e).__name__)
            mlflow.log_param("error_message", str(e)[:250])  # Truncate long errors

            # Log partial timing
            if "run_start_time" in locals():
                mlflow.log_metric("failed_after_seconds", time.time() - run_start_time)


def run_experiment(config_path="configs/config.yaml"):
    """
    Main function to run the entire counterfactual generation experiment
    with comprehensive MLflow tracking and logging
    """

    experiment_start_time = time.time()

    print("\n" + "=" * 70)
    print("🔬 STARTING COUNTERFACTUAL EXPERIMENT SUITE")
    print("=" * 70 + "\n")

    # 1. Load Configuration
    logger.info(f"📄 Loading config from: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        logger.error(f"ERROR: The config file at '{config_path}' is empty or invalid.")
        return

    # 2. Setup MLflow
    mlflow_config = config.get("mlflow", {})
    tracking_uri = mlflow_config.get("tracking_uri", "mlruns")
    experiment_name = mlflow_config.get("experiment_name", "Default_CF_Experiment")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info(f"📊 MLflow tracking URI: {mlflow.get_tracking_uri()}")
    logger.info(f"🧪 MLflow experiment: '{experiment_name}'")

    # 3. Dynamically load adapters
    ADAPTER_MAP = load_adapters()
    logger.info(
        f"✅ Discovered {len(ADAPTER_MAP)} adapters: {list(ADAPTER_MAP.keys())}"
    )

    # 4. Initialize DataManager
    logger.info("📂 Initializing DataManager...")
    data_manager = DataManager(config)

    # 5. Calculate total experiments
    n_total_experiments = (
        len(config["datasets_to_run"])
        * len(config["methods_to_run"])
        * len(config["anomaly_indices"])
    )
    logger.info(f"🎯 Total experiments to run: {n_total_experiments}")

    # Start top-level MLflow run grouping all experiments
    with mlflow.start_run(
        run_name=f"experiment_suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        nested=False,
    ) as main_run:

        # Log experiment-level information
        mlflow.set_tag("experiment_suite", "counterfactual_generation")
        mlflow.set_tag("start_time", datetime.now().isoformat())
        mlflow.log_param("config_path", config_path)
        mlflow.log_param("n_total_experiments", n_total_experiments)

        log_experiment_config(config, main_run.info.run_id)
        log_system_info()

        logger.info(f"🆔 Main Run ID: {main_run.info.run_id}")

        # Track progress
        completed_experiments = 0
        failed_experiments = 0

        # Iterate through datasets
        for dataset_idx, dataset_name in enumerate(config["datasets_to_run"]):
            logger.info(f"\n{'#'*70}")
            logger.info(
                f"📊 Dataset {dataset_idx+1}/{len(config['datasets_to_run'])}: {dataset_name}"
            )
            logger.info(f"{'#'*70}")

            with ExperimentTimer(f"dataset_{dataset_name}", main_run.info.run_id):
                env = data_manager.load_environment_for_dataset(dataset_name)

                # Iterate through methods
                for method_idx, method_name in enumerate(config["methods_to_run"]):
                    logger.info(f"\n{'-'*70}")
                    logger.info(
                        f"🔧 Method {method_idx+1}/{len(config['methods_to_run'])}: {method_name}"
                    )
                    logger.info(f"{'-'*70}")

                    adapter_class = ADAPTER_MAP.get(method_name)
                    if adapter_class is None:
                        logger.warning(
                            f"⚠️  Adapter for '{method_name}' not found. Skipping."
                        )
                        failed_experiments += len(config["anomaly_indices"])
                        continue

                    adapter = adapter_class(env)
                    method_params = config["method_params"].get(method_name, {})
                    n_cfs = config.get("n_cfs_to_generate", 5)

                    # Iterate through anomalies
                    for anomaly_idx, anomaly_index in enumerate(
                        config["anomaly_indices"]
                    ):
                        completed_experiments += 1
                        progress_pct = (
                            completed_experiments / n_total_experiments
                        ) * 100

                        logger.info(
                            f"\n📍 Anomaly {anomaly_idx+1}/{len(config['anomaly_indices'])} (Index: {anomaly_index})"
                        )
                        logger.info(
                            f"   Overall Progress: {completed_experiments}/{n_total_experiments} ({progress_pct:.1f}%)"
                        )

                        # Log progress to main run

                        mlflow.log_metric(
                            "experiments_completed",
                            completed_experiments,
                            step=completed_experiments,
                        )
                        mlflow.log_metric(
                            "progress_percentage",
                            progress_pct,
                            step=completed_experiments,
                        )

                        # Run single experiment
                        try:
                            run_single_counterfactual_experiment(
                                adapter=adapter,
                                env=env,
                                method_name=method_name,
                                method_params=method_params,
                                dataset_name=dataset_name,
                                anomaly_index=anomaly_index,
                                n_cfs=n_cfs,
                                parent_run_id=main_run.info.run_id,
                            )
                        except Exception as e:
                            logger.error(f"❌ Experiment failed: {e}")
                            failed_experiments += 1

        # Log final summary
        total_time = time.time() - experiment_start_time

        mlflow.log_metric("total_experiment_time", total_time)
        mlflow.log_metric("experiments_completed", completed_experiments)
        mlflow.log_metric("experiments_failed", failed_experiments)
        mlflow.log_metric(
            "success_rate",
            (
                (completed_experiments - failed_experiments) / completed_experiments
                if completed_experiments > 0
                else 0
            ),
        )
        mlflow.set_tag("end_time", datetime.now().isoformat())
        mlflow.set_tag("status", "COMPLETED")

        print("\n" + "=" * 70)
        print("✅ EXPERIMENT SUITE COMPLETE")
        print("=" * 70)
        logger.info(f"⏱️  Total time: {total_time:.2f}s ({total_time/60:.1f} minutes)")
        logger.info(
            f"✅ Completed: {completed_experiments - failed_experiments}/{completed_experiments}"
        )
        logger.info(f"❌ Failed: {failed_experiments}/{completed_experiments}")
        logger.info(f"\n📊 View results with:")
        logger.info(f"   mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")
        logger.info(f"\n🆔 Main Run ID: {main_run.info.run_id}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    run_experiment()
