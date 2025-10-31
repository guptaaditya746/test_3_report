import os
import joblib
import yaml
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import scipy.io
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

# Import any other PyOD models you want to support, e.g.
from pyod.models.lof import LOF
from pyod.models.ocsvm import OCSVM

# Add more models here as needed


def create_dummy_files(model_class=LOF, model_params=None):
    """
    Creates the project structure and populates with dummy data, scaler, and model.
    Args:
        model_class: PyOD model class to instantiate (default: LOF)
        model_params: dict of parameters for the model
    """
    if model_params is None:
        model_params = {}

    print("Setting up project structure and dummy files...")

    # Load real data
    print("Loading real data from 'scripts/Datasets/wine.mat'...")
    try:
        mat_file = "scripts/Datasets/wine.mat"
        data = scipy.io.loadmat(mat_file)
    except FileNotFoundError:
        print(f"ERROR: Real data file not found at '{mat_file}'.")
        print(
            "Please ensure the 'wine.mat' file is in the 'scripts/Datasets/' directory."
        )
        exit(1)

    X = data["X"]
    y = data["y"].flatten()

    # Prepare data
    x_normal = X[y == 0]
    x_anomalies = X[y == 1]
    x_train = x_normal
    y_train = np.ones(x_train.shape[0])
    x_test = x_anomalies
    y_test = -np.ones(x_test.shape[0])

    print(f"Loaded {x_train.shape[0]} normal samples for training.")
    print(f"Loaded {x_test.shape[0]} anomaly samples for testing.")

    # Scale data
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    # Instantiate model with parameters
    model = model_class(**model_params)
    model.fit(x_train_scaled)

    # Save data, scaler, model
    np.save("data/x_train.npy", x_train)
    np.save("data/y_train.npy", y_train)
    np.save("data/x_test.npy", x_test)
    np.save("data/y_test.npy", y_test)
    joblib.dump(scaler, "data/scaler.joblib")
    joblib.dump(model, "data/model.joblib")
    print("Saved data files to data/")


if __name__ == "__main__":
    # Example usage:
    # create_dummy_files(model_class=LOF, model_params={"n_neighbors": 20, "contamination": 0.1})
    # Or:
    # create_dummy_files(model_class=OCSVM, model_params={"kernel": "rbf", "nu": 0.05})

    try:
        create_dummy_files()
    except ImportError:
        print("\nError: Missing required packages.")
        print("Please install: pip install numpy scikit-learn joblib scipy pandas")
    except Exception as e:
        print(f"An error occurred: {e}")
