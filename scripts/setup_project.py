# scripts/setup_project.py

import os
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def create_dummy_files():
    """
    Creates the necessary directory structure and populates it with dummy
    data, models, and placeholder scripts for the experiment framework.
    """
    print("Setting up project structure and dummy files...")

    # --- 1. Create Directory Structure ---
    dirs_to_create = [
        "conductor/adapters",
        "external_methods/eace_repo",
        "external_methods/comte_repo",
        "data",
        "results",
        "tmp",  # For temporary file exchange
    ]
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    print(f"Created directories: {dirs_to_create}")

    # --- 2. Generate and Save Dummy Data ---
    print("Generating dummy data, model, and scaler...")
    # Create dummy training data
    x_train = np.random.rand(100, 10)  # 100 samples, 10 features
    y_train = np.ones(100)
    y_train[90:] = -1  # 10% anomalies

    # Create dummy testing data
    x_test = np.random.rand(50, 10)
    y_test = np.ones(50)
    y_test[45:] = -1  # A few test anomalies

    # Fit a scaler
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    # "Train" a dummy model (One-Class SVM for anomaly detection)
    model = OneClassSVM(gamma="auto").fit(x_train_scaled)

    # Save data, scaler, and model
    np.save("data/x_train.npy", x_train)
    np.save("data/y_train.npy", y_train)
    np.save("data/x_test.npy", x_test)
    np.save("data/y_test.npy", y_test)
    joblib.dump(scaler, "data/scaler.joblib")
    joblib.dump(model, "data/model.joblib")
    print("Saved data files to data/")

    # --- 3. Create Dummy External Method Silos ---
    print("Creating placeholder files for external method 'silos'...")

    # EACE Repo
    with open("external_methods/eace_repo/harness_eace.py", "w") as f:
        f.write(
            '# external_methods/eace_repo/harness_eace.py\n'
            'import argparse\n'
            'print("EACE Harness: This is a placeholder for the real method.")\n'
            '# In a real scenario, this script would load data, run EACE,\n'
            '# and save the counterfactuals to the output path.\n'
        )
    with open("external_methods/eace_repo/requirements.txt", "w") as f:
        f.write(
            '# Simulating a dependency conflict\n'
            'tensorflow==1.15.0\n'
            'numpy==1.16.0\n'
        )

    # COMTE Repo
    with open("external_methods/comte_repo/harness_comte.py", "w") as f:
        f.write(
            '# external_methods/comte_repo/harness_comte.py\n'
            'import argparse\n'
            'print("COMTE Harness: This is a placeholder for the real method.")\n'
            '# In a real scenario, this script would load data, run COMTE,\n'
            '# and save the counterfactuals to the output path.\n'
        )
    with open("external_methods/comte_repo/requirements.txt", "w") as f:
        f.write(
            '# Simulating a dependency conflict\n'
            'torch==1.9.0\n'
            'numpy==1.20.0\n'
        )
    print("Created placeholder files in external_methods/")

    # --- 4. Create empty __init__.py for adapters package ---
    with open("conductor/adapters/__init__.py", "w") as f:
        pass

    print("\nProject setup complete!")
    print("You can now proceed with developing the conductor logic.")


if __name__ == "__main__":
    # To run this script, you need to install the required packages first:
    # pip install numpy scikit-learn joblib
    try:
        create_dummy_files()
    except ImportError:
        print("\nError: Missing required packages.")
        print("Please install them by running: pip install numpy scikit-learn joblib")