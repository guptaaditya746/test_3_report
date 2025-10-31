import argparse
import joblib
import numpy as np
import os
import mlflow
import logging  # Added for basic logging matching comte_logic

# Import the refactored COMTE logic function
from comte_logic import run_comte

# Basic logging setup for the harness
logging.basicConfig(level=logging.INFO, format="[COMTE Harness]: %(message)s")

log = logging.getLogger(__name__)


def main():
    """
    Main entry point for the command-line harness.
    """
    parser = argparse.ArgumentParser(
        description="COMTE Counterfactual Generation Harness", allow_abbrev=False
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
        "--mlflow_run_id", type=str, required=True, help="MLflow Run ID to log to"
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

    # Parse known args first, rest are passed as COMTE hyperparameters
    args, unknown_params = parser.parse_known_args()

    # Parse the unknown params (hyperparameters for COMTE) into a dict
    comte_params = {}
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
                # Attempt to convert to native Python types
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        # Handle booleans and None
                        if value.lower() == "true":
                            value = True
                        elif value.lower() == "false":
                            value = False
                        elif value.lower() == "none":
                            value = None
                comte_params[key] = value
                i += 2  # Move past key and value
        else:
            log.warning(f"Unexpected argument format: {unknown_params[i]}. Skipping.")
            i += 1

    log.info(f"Received COMTE params: {comte_params}")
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

    # --- Re-open the MLflow run started by the Conductor ---
    with mlflow.start_run(run_id=args.mlflow_run_id):
        log.info(
            f"Re-opened MLflow run {args.mlflow_run_id}. Logging will be sent to the main server."
        )
        log.info(f"Generating {args.n_cfs} counterfactuals...")

        # --- Call the actual COMTE logic ---
        try:
            counterfactuals_raw = run_comte(
                query_raw=query_raw,
                model=model,
                scaler=scaler,
                x_train_raw=x_train_raw,
                threshold=args.threshold,
                n_cfs=args.n_cfs,  # may not be needed if in comte_params
                params=comte_params,
            )
        except Exception as e:
            log.error(f"ERROR during COMTE execution: {e}", exc_info=True)
            np.save(args.output, np.array([]))
            exit(1)

        log.info(f"Saving results ({len(counterfactuals_raw)} CFs) to {args.output}")
        try:
            np.save(args.output, counterfactuals_raw)
        except Exception as e:
            log.error(f"ERROR saving results to {args.output}: {e}")
            exit(1)

    log.info("Harness finished successfully.")


if __name__ == "__main__":
    main()
