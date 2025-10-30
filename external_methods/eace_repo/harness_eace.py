import argparse
import joblib
import numpy as np
import os
import logging  # Added for basic logging matching eace_logic

# Import the refactored EACE logic function
from eace_logic import run_eace

# Basic logging setup for the harness
logging.basicConfig(level=logging.INFO, format="[EACE Harness]: %(message)s")
log = logging.getLogger(__name__)


def calculate_threshold(model, scaler, x_train_raw):
    """
    Calculates the anomaly threshold based on the model and training data.
    Mirrors the logic that would be in the DataManager.
    """
    log.info("Calculating anomaly threshold...")
    if hasattr(model, "threshold_") and model.threshold_ is not None:
        threshold = model.threshold_
        log.info(f"Using pre-defined threshold from model: {threshold:.4f}")
    else:
        log.info(
            "Model has no threshold_, calculating from 90th percentile of train scores..."
        )
        x_train_scaled = scaler.transform(x_train_raw)
        train_scores = model.decision_function(x_train_scaled)
        # Using 90th percentile as a common default, could be parameterized if needed
        threshold = np.percentile(train_scores, 90)
        log.info(f"Calculated threshold: {threshold:.4f}")
    return threshold


def main():
    """
    Main entry point for the command-line harness.
    """
    parser = argparse.ArgumentParser(
        description="EACE Counterfactual Generation Harness"
    )
    parser.add_argument(
        "--query", type=str, required=True, help="Path to the raw query .npy file"
    )
    parser.add_argument(
        "--model", type=str, required=True, help="Path to the model .joblib file"
    )
    parser.add_argument(
        "--scaler", type=str, required=True, help="Path to the scaler .joblib file"
    )
    # Added x_train argument
    parser.add_argument(
        "--x_train", type=str, required=True, help="Path to the raw x_train .npy file"
    )
    parser.add_argument(
        "--threshold", type=float, required=True, help="Anomaly decision threshold"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the resulting CFs .npy file",
    )
    parser.add_argument(
        "--n_cfs", type=int, required=True, help="Number of CFs to generate"
    )

    # Parse known args first, rest are passed as EACE hyperparameters
    args, unknown_params = parser.parse_known_args()

    # Parse the unknown params (hyperparameters for EACE) into a dict
    eace_params = {}
    i = 0
    while i < len(unknown_params):
        if unknown_params[i].startswith("--"):
            key = unknown_params[i][2:]
            # Check if the next item is also a key (flag with no value) or the last item
            if (i + 1 >= len(unknown_params)) or unknown_params[i + 1].startswith("--"):
                # Handle flags or potentially missing values if needed, here assuming key=value
                log.warning(
                    f"Parameter '{key}' seems to be a flag or missing a value. Skipping or handle as needed."
                )
                i += 1  # Move to next potential key
            else:
                value = unknown_params[i + 1]
                # Attempt to convert numeric strings to float/int
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        pass  # Keep as string if conversion fails
                eace_params[key] = value
                i += 2  # Move past key and value
        else:
            log.warning(f"Unexpected argument format: {unknown_params[i]}. Skipping.")
            i += 1

    log.info(f"Received EACE params: {eace_params}")
    log.info("Loading data...")
    # Load all the data passed by the Conductor
    try:
        query_raw = np.load(args.query)
        model = joblib.load(args.model)
        scaler = joblib.load(args.scaler)
        x_train_raw = np.load(args.x_train)  # Load x_train
    except FileNotFoundError as e:
        log.error(f"ERROR! File not found: {e}", exc_info=True)
        exit(1)
    except Exception as e:
        log.error(f"ERROR loading files: {e}", exc_info=True)
        exit(1)

    log.info(f"Generating {args.n_cfs} counterfactuals...")

    # --- Call the actual EACE logic ---
    try:
        counterfactuals_raw = run_eace(
            query_raw=query_raw,
            model=model,
            scaler=scaler,
            x_train_raw=x_train_raw,  # Pass x_train
            threshold=args.threshold,  # Pass threshold from args
            n_cfs=args.n_cfs,
            params=eace_params,  # Pass EACE hyperparameters
        )
    except Exception as e:
        log.error(f"ERROR during EACE execution: {e}", exc_info=True)  # Log traceback
        # Optionally save an empty file or signal error state if needed
        np.save(args.output, np.array([]))  # Save empty file so loader doesn't fail
        exit(1)  # Fail with an error code

    log.info(f"Saving results ({len(counterfactuals_raw)} CFs) to {args.output}")
    # Save the results where the Conductor expects them
    try:
        np.save(args.output, counterfactuals_raw)
    except Exception as e:
        log.error(f"ERROR saving results to {args.output}: {e}")
        exit(1)  # Fail with an error code

    log.info("Harness finished successfully.")


if __name__ == "__main__":
    main()
