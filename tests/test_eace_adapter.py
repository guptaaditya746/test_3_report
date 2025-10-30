# tests/test_eace_adapter.py

import pytest
import numpy as np
import subprocess
from pathlib import Path

from src.adapters.eace_adapter import EaceAdapter


@pytest.fixture
def mock_env_bundle(tmp_path):
    """Creates a mock environment bundle and temporary files for the adapter test."""
    # Create a dummy config within the bundle
    config = {
        'silo_paths': {
            'eace': '/fake/path/to/venv_eace/bin/python'
        }
    }
    
    # Create dummy tmp directory for the adapter to use
    (tmp_path / "tmp").mkdir()
    
    return {
        "model": "mock_model",
        "scaler": "mock_scaler",
        "threshold": 0.5,
        "config": config
    }


def test_eace_adapter_builds_command_and_returns_results(mock_env_bundle, monkeypatch):
    """
    Tests if the EaceAdapter correctly builds the subprocess command,
    and can load the results file created by the (mocked) subprocess.
    """
    adapter = EaceAdapter(mock_env_bundle)
    
    # Dummy data for the test
    dummy_query = np.random.rand(10)
    dummy_cfs_result = np.random.rand(5, 10) # 5 CFs, 10 features
    
    # --- Mocking the subprocess call ---
    def mock_subprocess_run(*args, **kwargs):
        # This function will be called instead of the real subprocess.run
        
        # Check if the command was built correctly
        command_list = args[0]
        assert command_list[0] == '/fake/path/to/venv_eace/bin/python'
        assert 'external_methods/eace_repo/harness_eace.py' in command_list
        assert '--query' in command_list
        assert '--output' in command_list
        assert '--n_cfs' in command_list and '5' in command_list
        
        # Simulate the harness script creating the output file
        output_path = command_list[command_list.index('--output') + 1]
        np.save(output_path, dummy_cfs_result)
        
        # Return a dummy CompletedProcess object
        return subprocess.CompletedProcess(args=command_list, returncode=0)

    # Apply the mock
    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
    
    # --- Run the adapter's generate method ---
    generated_cfs = adapter.generate(raw_query=dummy_query, n_cfs=5)
    
    # --- Assertions ---
    assert isinstance(generated_cfs, np.ndarray)
    assert generated_cfs.shape == (5, 10)
    np.testing.assert_array_equal(generated_cfs, dummy_cfs_result)