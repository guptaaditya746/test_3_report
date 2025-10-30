import joblib
import numpy as np
import yaml
import os
from pathlib import Path


class DataManager:
    """
    Handles loading all data, models, and scalers.
    It prepares the "Environment Bundle" for the experiment.
    """

    def __init__(self, config_path: Path, data_dir: Path):
        """
        Initializes the DataManager with paths.

        Args:
            config_path (Path): Path to the main config.yaml file.
            data_dir (Path): Path to the 'data/' directory.
        """
        print(f"Loading configuration from: {config_path}")
        self.config_path = config_path
        self.data_dir = data_dir
        self.config = self._load_config()

    def _load_config(self) -> dict:
        """Loads the main config.yaml file."""
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def _load_model_and_scaler(self) -> tuple:
        """Loads the pre-trained model and scaler."""
        model_path = self.data_dir / self.config["data"]["model_file"]
        scaler_path = self.data_dir / self.config["data"]["scaler_file"]

        print(f"Loading model from: {model_path}")
        model = joblib.load(model_path)

        print(f"Loading scaler from: {scaler_path}")
        scaler = joblib.load(scaler_path)

        return model, scaler

    def _load_data(self) -> tuple:
        """Loads all the raw .npy data files."""
        print("Loading data files (x_train, y_train, x_test, y_test)...")
        x_train = np.load(self.data_dir / self.config["data"]["x_train"])
        y_train = np.load(self.data_dir / self.config["data"]["y_train"])
        x_test = np.load(self.data_dir / self.config["data"]["x_test"])
        y_test = np.load(self.data_dir / self.config["data"]["y_test"])

        # print data shapes for verification
        print(f"  - x_train shape: {x_train.shape}")
        print(f"  - y_train shape: {y_train.shape}")
        print(f"  - x_test shape: {x_test.shape}")
        print(f"  - y_test shape: {y_test.shape}")

        # inspect few samples
        print(f"  - x_train sample: {x_train[0]}")
        print(f"  - y_train sample: {y_train[0]}")
        print(f"  - x_test sample: {x_test[0]}")
        print(f"  - y_test sample: {y_test[0]}")


        return x_train, y_train, x_test, y_test

    def _determine_threshold(self, model, scaler, x_train) -> float:
        """
        Determines the anomaly decision threshold.

        It first checks if the model (from PyOD) has a .threshold_
        attribute. If not, it calculates one using the contamination
        level from the config and the training data scores.
        """
        # --- NOVELTY DETECTION THRESHOLDING ---
        # The model was trained ONLY on normal data. The goal of a counterfactual
        # is to have a score similar to the normal training data.
        # The pyod `threshold_` is based on a `contamination` assumption which is
        # incorrect for our 100% clean training set.
        #
        # Therefore, we will define the threshold as the 95th percentile of the
        # scores of the NORMAL training data. Any counterfactual with a score
        # below this value is considered "normal enough".
        
        print("Calculating threshold for novelty detection setup...")
        print("  (Ignoring model's internal threshold as it assumes contamination in training data)")
        
        x_train_scaled = scaler.transform(x_train)
        train_scores = model.decision_function(x_train_scaled)
        
        # Set the threshold as the 95th percentile of the scores of the normal data.
        threshold = np.percentile(train_scores, 95)
        print(f"Calculated threshold as 95th percentile of normal data scores: {threshold:.4f}")
        
        return threshold

    def load_environment(self) -> dict:
        """
        Loads all components and returns the "Environment Bundle".
        This is the main method called by the Experiment Runner.

        Returns:
            dict: A dictionary containing all necessary objects for the run.
        """
        model, scaler = self._load_model_and_scaler()
        x_train, y_train, x_test, y_test = self._load_data()

        # We need x_train to calculate the threshold if it's not pre-set
        threshold = self._determine_threshold(model, scaler, x_train)

        environment_bundle = {
            "model": model,
            "scaler": scaler,
            "x_train": x_train,
            "y_train": y_train,
            "x_test": x_test,
            "y_test": y_test,
            "threshold": threshold,
            "config": self.config,
        }

        print("✅ Environment Bundle successfully loaded.")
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
