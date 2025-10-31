import subprocess
import os
import numpy as np
import mlflow
from base_method import BaseCounterfactualMethod
# Define paths for temporary data exchange
TMP_PATH = "tmp"
TMP_QUERY_PATH = os.path.join(TMP_PATH, "query.npy")
TMP_OUTPUT_PATH = os.path.join(TMP_PATH, "cfs_out.npy")


class EaceAdapter(BaseCounterfactualMethod):

    def generate(self, raw_query, n_cfs, mlflow_run_id, dataset_name, **params):
        """
        Generates counterfactuals by calling the EACE Silo as a subprocess.
        """
        print(f"[EaceAdapter]: Preparing to call EACE Harness for {n_cfs} CFs...")

        # 1. Save the raw query to the tmp file
        np.save(TMP_QUERY_PATH, raw_query)

        # Get silo paths from config
        eace_python_path = self.config['silo_paths']['eace']
        eace_harness_path = "external_methods/eace_repo/harness_eace.py"
        
        # Get dataset-specific paths from the environment bundle
        dataset_paths = self.config['datasets'][dataset_name]
        model_path = os.path.join(dataset_paths['data_path'], 'model.joblib')
        scaler_path = os.path.join(dataset_paths['data_path'], 'scaler.joblib')
        x_train_path = self.env['x_train_path'] # Use path from env bundle

        # 2. Build the command
        command = [
            eace_python_path,
            eace_harness_path,
            "--query",
            TMP_QUERY_PATH,
            "--model",
            model_path,
            "--scaler",
            scaler_path,
            "--x_train",
            x_train_path,
            "--threshold",
            str(self.threshold), # Pass the threshold from the conductor
            "--output",
            TMP_OUTPUT_PATH,
            "--n_cfs",
            str(n_cfs),
        ]
        # Add the MLflow run ID
        command.extend(["--mlflow_run_id", mlflow_run_id])

        # Add any extra params from the config (e.g., param1, param2)
        for key, value in params.items():
            command.extend([f"--{key}", str(value)])

        print(f"[EaceAdapter]: Running command: {' '.join(command)}")

        # 3. Run the subprocess
        try:
            if not os.path.exists(eace_python_path):
                print(f"FATAL ERROR: EACE Python env not found at '{eace_python_path}'")
                print("Please check the 'silo_paths' section in your config.yaml")
                raise FileNotFoundError(
                    f"Python executable not found: {eace_python_path}"
                )

            result = subprocess.run(
                command,
                check=True,
                capture_output=True,  # Capture stdout/stderr
                text=True,  # Decode as text
            )
            print("[EaceAdapter]: Harness executed successfully.")
            # --- Always print harness output for debugging ---
            # This allows us to see the logs from the silo even on success.
            if result.stdout:
                print("--- Harness STDOUT ---")
                print(result.stdout)
            if result.stderr:
                print("--- Harness STDERR ---")
                print(result.stderr)

        except subprocess.CalledProcessError as e:
            print(f"[EaceAdapter]: ERROR! The EACE Harness script failed.")
            print("--- Harness STDOUT ---")
            print(e.stdout)
            print("--- Harness STDERR ---")
            print(e.stderr)
            raise e  # Re-raise the exception to stop the experiment

        # 4. Load the results from the tmp file
        print(f"[EaceAdapter]: Loading results from {TMP_OUTPUT_PATH}")
        raw_cfs = np.load(TMP_OUTPUT_PATH)

        return raw_cfs
