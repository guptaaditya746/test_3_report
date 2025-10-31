# tests/test_data_loader.py

import pytest
import numpy as np
import joblib
import yaml
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.data_loader import DataManager


@pytest.fixture(scope="module")
def setup_test_environment(tmp_path_factory):
    """Creates a temporary directory with dummy data, model, and config."""
    base_path = tmp_path_factory.mktemp("data_manager_test")
    data_dir = base_path / "data"
    configs_dir = base_path / "configs"
    data_dir.mkdir()
    configs_dir.mkdir()

    # Create dummy config
    config_path = configs_dir / "config.yaml"
    dummy_config_content = {
        "data": {
            "model_file": "model.joblib",
            "scaler_file": "scaler.joblib",
            "x_train": "x_train.npy",
            "y_train": "y_train.npy",
            "x_test": "x_test.npy",
            "y_test": "y_test.npy",
        },
        "model_params": {"contamination": 0.1},
    }
    with open(config_path, "w") as f:
        yaml.dump(dummy_config_content, f)

    # Create dummy data, model, scaler
    x_train = np.random.rand(100, 10)
    np.save(data_dir / "x_train.npy", x_train)
    scaler = StandardScaler().fit(x_train)
    joblib.dump(scaler, data_dir / "scaler.joblib")
    model = OneClassSVM(gamma="auto").fit(scaler.transform(x_train))
    joblib.dump(model, data_dir / "model.joblib")

    return config_path, data_dir


def test_data_manager_loads_environment_successfully(setup_test_environment):
    """Tests if DataManager loads all components into the environment bundle."""
    config_path, data_dir = setup_test_environment
    manager = DataManager(config_path=config_path, data_dir=data_dir)
    env = manager.load_environment()

    assert "model" in env and isinstance(env["model"], OneClassSVM)
    assert "scaler" in env and isinstance(env["scaler"], StandardScaler)
    assert "x_train" in env and isinstance(env["x_train"], np.ndarray)
    assert "threshold" in env and isinstance(env["threshold"], float)
    assert "config" in env and isinstance(env["config"], dict)
    assert env["x_train"].shape == (100, 10)
    assert env["threshold"] != 0.0
