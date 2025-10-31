import joblib
import numpy as np
from pathlib import Path
import mlflow


class DataManager:
    """
    Handles loading data, models, and scalers for a specific dataset.
    It prepares the "Environment Bundle" for a given dataset name.
    """

    def __init__(self, config: dict):
        """
        Initializes the DataManager with paths.

        Args:
            config (dict): The loaded config.yaml file content.
        """
        self.config = config

    def _load_for_dataset(self, dataset_name: str) -> tuple:
        """Loads the model, scaler, and data files for a given dataset."""
        try:
            dataset_paths = self.config["datasets"][dataset_name]
            data_dir = Path(dataset_paths["data_path"])
        except KeyError:
            raise ValueError(f"Dataset '{dataset_name}' not found in config.yaml")

        print(f"Loading artifacts from: {data_dir}")
        model = joblib.load(data_dir / "model.joblib")
        scaler = joblib.load(data_dir / "scaler.joblib")
        x_train = np.load(data_dir / "x_train.npy")
        y_train = np.load(data_dir / "y_train.npy")
        x_test = np.load(data_dir / "x_test.npy")
        y_test = np.load(data_dir / "y_test.npy")

        return model, scaler, x_train, y_train, x_test, y_test

    def _determine_threshold(self, model, scaler, x_train: np.ndarray) -> float:
        """
        Determines the anomaly decision threshold for a novelty detection setup.

        Determinig threshold is vital for our work , since we saw threshold given by model leads to zero valid counterfactuals.
        If the model has a predefined threshold attribute, it uses that. Otherwise, it calculates the threshold as the 95th percentile
        of the decision function scores on the training data.
        What other ways can we determine threshold here?
        if hasattr(model, 'threshold_'):
            print("Using model's predefined threshold for novelty detection setup.")
            return model.threshold_
        else:
            print("Calculating threshold for novelty detection setup...")
        """
        print("Calculating threshold for novelty detection setup...")
        x_train_scaled = scaler.transform(x_train)
        train_scores = model.decision_function(x_train_scaled)
        threshold = np.percentile(train_scores, 95)
        print(
            f"Calculated threshold as 95th percentile of normal data scores: {threshold:.4f}"
        )
        mlflow.log_param("threshold_95_percentile", threshold)

        mlflow.log_metric("train_scores_min", float(np.min(train_scores)))
        mlflow.log_metric("train_scores_max", float(np.max(train_scores)))
        mlflow.log_metric("train_scores_mean", float(np.mean(train_scores)))

        return threshold

    def load_environment_for_dataset(self, dataset_name: str) -> dict:
        """
        Loads all components for a specific dataset and returns the "Environment Bundle".

        Returns:
            dict: A dictionary containing all necessary objects for the run.
        """
        mlflow.set_tag("dataset_name", dataset_name)
        print(f"\n--- Loading Environment for Dataset: {dataset_name} ---")
        model, scaler, x_train, y_train, x_test, y_test = self._load_for_dataset(
            dataset_name
        )

        threshold = self._determine_threshold(model, scaler, x_train)

        environment_bundle = {
            "model": model,
            "scaler": scaler,
            "x_test": x_test,
            "y_test": y_test,
            "threshold": threshold,
            "config": self.config,
            # Pass through the raw x_train for the harness
            "x_train_path": str(
                Path(self.config["datasets"][dataset_name]["data_path"]) / "x_train.npy"
            ),
        }

        print("✅ Environment Bundle successfully loaded.")
        # Log data shapes as metrics
        mlflow.log_metric("x_train_samples", x_train.shape[0])
        mlflow.log_metric("x_train_features", x_train.shape[1])
        mlflow.log_metric("x_test_samples", x_test.shape[0])
        mlflow.log_metric("x_test_features", x_test.shape[1])

        return environment_bundle


# if __name__ == "__main__":
#     # Example of how to use this class from main.py

#     # These paths would be set at the top of main.py
#     CONFIG_PATH = Path("configs/config.yaml")
#     DATA_DIR = Path("data")

#     # --- This is just a test, we need to create a dummy config first ---
#     print("--- Running DataManager Test ---")
#     if not os.path.exists("configs"):
#         os.makedirs("configs")
#     if not os.path.exists("data"):
#         os.makedirs("data")

#     # Create a dummy config for testing
#     dummy_config = {
#         "data": {
#             "model_file": "model.joblib",
#             "scaler_file": "scaler.joblib",
#             "x_train": "x_train.npy",
#             "y_train": "y_train.npy",
#             "x_test": "x_test.npy",
#             "y_test": "y_test.npy",
#         },
#         "model_params": {"contamination": 0.1},
#     }
#     with open(CONFIG_PATH, "w") as f:
#         yaml.dump(dummy_config, f)

#     # Create dummy data, model, and scaler for testing
#     try:
#         from sklearn.preprocessing import StandardScaler
#         from sklearn.ensemble import IsolationForest

#         # Dummy data
#         np.save(DATA_DIR / "x_train.npy", np.random.rand(100, 10))
#         np.save(DATA_DIR / "y_train.npy", np.random.randint(0, 2, 100))
#         np.save(DATA_DIR / "x_test.npy", np.random.rand(20, 10))
#         np.save(DATA_DIR / "y_test.npy", np.random.randint(0, 2, 20))

#         # Dummy scaler
#         scaler = StandardScaler()
#         scaler.fit(np.random.rand(100, 10))
#         joblib.dump(scaler, DATA_DIR / "scaler.joblib")

#         # Dummy model (with no .threshold_ attribute to test calculation)
#         model = IsolationForest(contamination=0.1)
#         model.fit(scaler.transform(np.random.rand(100, 10)))
#         joblib.dump(model, DATA_DIR / "model.joblib")

#         # --- This is what you'd do in main.py ---
#         manager = DataManager(config_path=CONFIG_PATH, data_dir=DATA_DIR)
#         env = manager.load_environment()

#         print("\n--- Environment Bundle Contents ---")
#         print(f"Model loaded: {env['model']}")
#         print(f"Scaler loaded: {env['scaler']}")
#         print(f"x_test shape: {env['x_test'].shape}")
#         print(f"Anomaly Threshold: {env['threshold']}")
#         print("-----------------------------------")

#     except ImportError:
#         print("\nSkipping test run (scikit-learn not found).")
#         print("Please install scikit-learn, pyod, and pyyaml in your conductor_env.")
#     except Exception as e:
#         print(f"\nTest run failed: {e}")
#         print("Please ensure dummy files exist or required libraries are installed.")
