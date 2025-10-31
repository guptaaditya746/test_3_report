import numpy as np
import logging
from sklearn.preprocessing import StandardScaler
import mlflow
import time
from typing import Dict
from pyod.models.base import BaseDetector

# Import the refactored components
from comte_api import CoMTE
# --- FIXED IMPORTS ---
from comte_utils import setup_logging 
from comte_logging import log_comte_diagnostics_to_mlflow # <-- Use the correct logger

# --- Setup logging using the utility ---
setup_logging()
log = logging.getLogger(__name__)

# ==============================================================================
# --- Top-Level Function for Harness ---
# ==============================================================================

def run_comte(
    query_raw: np.ndarray,
    model: BaseDetector,
    scaler: StandardScaler,
    x_train_raw: np.ndarray,
    threshold: float,
    n_cfs: int,
    params: dict,
) -> np.ndarray:
    """
    The main function called by harness_comte.py.
    MODIFIED: Now uses CoMTE API for counterfactual generation.

    Args:
        query_raw: The raw anomaly instance (1D numpy array).
        model: Pre-trained PyOD model object.
        scaler: Pre-fitted scaler object.
        x_train_raw: Raw training data (for feature ranges).
        threshold: Anomaly decision threshold.
        n_cfs: Number of counterfactuals to generate.
        params: Dictionary of comte-specific hyperparameters.
            - mode: 'opt' or 'brute' (default: 'opt')
            - max_changes: Max features to modify per CF (default: 10)
            - n_calls: Optimization calls for Bayesian search (default: 50)
            - reg_weight: Sparsity regularization (default: 0.1)
            - optim_method: 'gp', 'gbrt', or 'random' (default: 'gp')
            - num_distractors: Number of reference samples (default: 2)
            - threads: Number of threads (default: auto)

    Returns:
        np.ndarray: Array of raw counterfactuals, shape (n_cfs, n_features).
    """

    # Get the run ID
    active_run = mlflow.active_run()
    run_id = active_run.info.run_id if active_run else None

    log.info(f"--- Running CoMTE Generation with CoMTE API ---")
    log.info(f"Query shape: {query_raw.shape}")
    log.info(f"Num CFs requested: {n_cfs}")
    log.info(f"Params received: {params}")

    # Ensure query is a 1D array
    if query_raw.ndim > 1:
        if query_raw.shape[0] == 1:
            query_raw = query_raw.flatten()
        else:
            raise ValueError(
                f"query_raw should be a 1D array or (1, n_features), got {query_raw.shape}"
            )

    # Scale the query using the provided scaler
    query_scaled = scaler.transform(query_raw.reshape(1, -1)).flatten()
    
    # Scale training data for CoMTE
    x_train_scaled = scaler.transform(x_train_raw)
    
    # Create dummy labels (CoMTE uses these for distractor selection)
    # Use model predictions as labels
    y_train = model.predict(x_train_scaled)
    
    log.info(f"Query scaled shape: {query_scaled.shape}")
    log.info(f"Training data scaled shape: {x_train_scaled.shape}")

    # Extract CoMTE-specific parameters
    comte_params = {
        'mode': params.get('mode', 'opt'),
        'silent': params.get('silent', True),
        'num_distractors': params.get('num_distractors', 2),
        'dont_stop': params.get('dont_stop', False),
        'threads': params.get('threads', None),
        'max_changes': params.get('max_changes', 10),
        'n_calls': params.get('n_calls', 50),
        'reg_weight': params.get('reg_weight', 0.1),
        'optim_method': params.get('optim_method', 'gp'),
    }

    log.info(f"CoMTE parameters: {comte_params}")

    # Initialize CoMTE explainer
    comte_explainer = CoMTE(
        model=model,
        X_train=x_train_scaled,
        y_train=y_train,
       **comte_params
    )

    # Generate counterfactuals
    final_cfs_scaled = []
    
    for cf_idx in range(n_cfs):
        cf_start = time.time()
        log.info(f"Generating CF {cf_idx + 1}/{n_cfs}")
        
        try:
            # Generate counterfactual in scaled space
            cf_scaled, pred_label, metadata = comte_explainer.explain(
                query_scaled,
                target_class=0,  # Target normal class
                return_metadata=True,
                mlflow_run_id=run_id,
            )
            
            metadata['score'] = metadata.get('final_score') # Add score for logging
            final_cfs_scaled.append(cf_scaled)            

            score_val = metadata.get('score')
            score_str = f"{score_val:.4f}" if isinstance(score_val, (int, float)) else "N/A"
            log.info(
                f"CF {cf_idx + 1} generated: "
                f"features_changed={metadata['num_changes']}, "
                f"score={score_str}"
            )
            cf_end = time.time()
            log.info(f"Time taken for CF {cf_idx + 1}: {cf_end - cf_start:.2f} seconds")

            
            if run_id:
               
                log_comte_diagnostics_to_mlflow(cf_idx, metadata, threshold, run_id)
            else:
                log.warning("No active MLflow run, skipping diagnostics logging.")
 
        except Exception as e:
            log.error(f"Error generating CF {cf_idx + 1}: {e}")
            # Use previous CF or query as fallback
            if final_cfs_scaled:
                final_cfs_scaled.append(final_cfs_scaled[-1].copy())
            else:
                final_cfs_scaled.append(query_scaled.copy())
    
    # Convert to numpy array
    final_cfs_scaled = np.array(final_cfs_scaled)
    
    # Inverse transform back to raw space
    final_cfs_raw = scaler.inverse_transform(final_cfs_scaled)
    
    log.info(f"Generated {len(final_cfs_raw)} counterfactuals")
    log.info(f"Final CFs shape: {final_cfs_raw.shape}")
    log.info(f"--- CoMTE Generation Complete ---")
    
    return final_cfs_raw
