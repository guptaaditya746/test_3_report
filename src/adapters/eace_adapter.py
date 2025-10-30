import subprocess
import os
import numpy as np
# import sys
from base_method import BaseCounterfactualMethod

# --- Define paths to the Silo ---
# This assumes the script is run from the root of the project
EACE_REPO_PATH = "external_methods/eace_repo"
EACE_HARNESS_PATH = os.path.join(EACE_REPO_PATH, "harness_eace.py")
EACE_PYTHON_PATH = "/home/prims/Projects/del/test_3_report/external_methods/eace_repo/venv_eace/bin/python"
# Define paths for temporary data exchange
TMP_PATH = "tmp"
TMP_QUERY_PATH = os.path.join(TMP_PATH, "query.npy")
TMP_OUTPUT_PATH = os.path.join(TMP_PATH, "cfs_out.npy")


class EaceAdapter(BaseCounterfactualMethod):

    def generate(self, raw_query, n_cfs, **params):
        """
        Generates counterfactuals by calling the EACE Silo as a subprocess.
        """
        print(f"[EaceAdapter]: Preparing to call EACE Harness for {n_cfs} CFs...")

        # 1. Save the raw query to the tmp file
        np.save(TMP_QUERY_PATH, raw_query)

        # 2. Build the command
        # Note: We pass original model/scaler paths directly.
        # This is simpler than re-saving them to tmp.
        command = [
            EACE_PYTHON_PATH,
            EACE_HARNESS_PATH,
            "--query",
            TMP_QUERY_PATH,
            "--model",
            "data/model.joblib",
            "--scaler",
            "data/scaler.joblib",
            "--x_train",
            "data/x_train.npy",  # <-- ADD THIS LINE
            "--threshold",
            str(self.threshold), # Pass the threshold from the conductor
            "--output",
            TMP_OUTPUT_PATH,
            "--n_cfs",
            str(n_cfs),
        ]

        # Add any extra params from the config (e.g., param1, param2)
        for key, value in params.items():
            command.extend([f"--{key}", str(value)])

        print(f"[EaceAdapter]: Running command: {' '.join(command)}")

        # 3. Run the subprocess
        try:
            # We use 'sys.executable' to run the subprocess with the same Python
            # as the main script, if we weren't managing separate envs.
            # But here, we MUST specify the EACE_PYTHON_PATH.
            if not os.path.exists(EACE_PYTHON_PATH):
                print(f"FATAL ERROR: EACE Python env not found at '{EACE_PYTHON_PATH}'")
                print("Please check the 'silo_paths' section in your config.yaml")
                raise FileNotFoundError(
                    f"Python executable not found: {EACE_PYTHON_PATH}"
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
