# scripts/setup_project.py

import os
import joblib
import yaml
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from pathlib import Path
import scipy.io
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from pyod.models.lof import LOF
def create_dummy_files():
    """
    Creates the necessary directory structure and populates it with dummy
    data, models, and placeholder scripts for the experiment framework.
    """
    print("Setting up project structure and dummy files...")
 
    # --- 2. Load Real Data from cover.mat ---
    print("Loading real data from 'scripts/datasets/cover.mat'...")
    try:
        # Assuming the script is run from the project root
        mat_file = "scripts/Datasets/cover.mat"
        data = scipy.io.loadmat(mat_file)
    except FileNotFoundError:
        print(f"ERROR: Real data file not found at '{mat_file}'.")
        print("Please ensure the 'cover.mat' file is in the 'scripts/datasets/' directory.")
        exit(1)
        
    X = data["X"]
    y = data["y"].flatten()
    
    # Separate normal data (y=0) and anomaly data (y=1)
    x_normal = X[y == 0]
    x_anomalies = X[y == 1]
    
    # Use normal data for training and anomalies for testing
    x_train = x_normal
    y_train = np.ones(x_train.shape[0]) # Label for normal is 1
    
    x_test = x_anomalies
    y_test = -1 * np.ones(x_test.shape[0]) # Label for anomaly is -1
    
    print(f"Loaded {x_train.shape[0]} normal samples for training.")
    print(f"Loaded {x_test.shape[0]} anomaly samples for testing.")
    
    # Fit a scaler
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    # "Train" a dummy model (One-Class SVM for anomaly detection)
    model = LOF(n_neighbors=10, contamination=0.1).fit(x_train_scaled)

    # Save data, scaler, and model
    np.save("data/x_train.npy", x_train)
    np.save("data/y_train.npy", y_train)
    np.save("data/x_test.npy", x_test)
    np.save("data/y_test.npy", y_test)
    joblib.dump(scaler, "data/scaler.joblib")
    joblib.dump(model, "data/model.joblib")
    print("Saved data files to data/")


if __name__ == "__main__":
    # To run this script, you need to install the required packages first:
    # pip install numpy scikit-learn joblib scipy pandas
    try:
        create_dummy_files()
    except ImportError:
        print("\nError: Missing required packages.")
        print("Please install them by running: pip install numpy scikit-learn joblib scipy pandas")
    except Exception as e:
        print(f"An error occurred: {e}")