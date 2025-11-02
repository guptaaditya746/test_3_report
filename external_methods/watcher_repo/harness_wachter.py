import argparse
import joblib
import numpy as np
import mlflow
import logging
import torch
from WachterEtAl import wachter_recourse, wachter_recourse_gradient_free, wachter_recourse_genetic

# Basic logging setup for the harness
logging.basicConfig(level=logging.INFO, format="[Wachter Harness]: %(message)s")
log = logging.getLogger(__name__)


class ProbaModelAdapter:
    """
    Adapts a PyOD model (with decision_function) to a scikit-learn-like
    classifier (with predict_proba) for compatibility with Wachter's method.
    """
    def __init__(self, pyod_model, threshold, scaler):
        self.model = pyod_model
        self.threshold = threshold
        self.scaler = scaler

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Predicts probability of being 'normal' (class 0) or 'anomaly' (class 1).

        Args:
            X_raw: A numpy array of raw (unscaled) data.

        Returns:
            A numpy array of shape (n_samples, 2) with probabilities.
        """
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)

        # 1. Scale data
        X_scaled = self.scaler.transform(X_raw)

        # 2. Get anomaly scores
        scores = self.model.decision_function(X_scaled)

        # 3. Convert scores to probabilities using a sigmoid function
        # The sigmoid is centered around the threshold.
        # Scores > threshold -> p_anomaly > 0.5
        # Scores < threshold -> p_anomaly < 0.5
        # We add a scaling factor 'k' to make the sigmoid steeper, which helps
        # the optimizer by providing a stronger gradient signal.
        k = 10.0
        p_anomaly = 1 / (1 + np.exp(-k * (scores - self.threshold)))

        # Create the (n_samples, 2) probability array
        p_normal = 1 - p_anomaly
        probas = np.vstack([p_normal, p_anomaly]).T

        return probas


def main():
    """Main entry point for the command-line harness."""
    parser = argparse.ArgumentParser(description="Wachter Counterfactual Generation Harness", allow_abbrev=False)
    parser.add_argument("--query", type=str, required=True, help="Path to the raw query .npy file")
    parser.add_argument("--model", type=str, required=True, help="Path to the model .joblib file")
    parser.add_argument("--scaler", type=str, required=True, help="Path to the scaler .joblib file")
    parser.add_argument("--x_train", type=str, required=True, help="Path to the raw x_train .npy file")
    parser.add_argument("--threshold", type=float, required=True, help="Anomaly decision threshold")
    parser.add_argument("--mlflow_run_id", type=str, required=True, help="MLflow Run ID to log to")
    parser.add_argument("--output", type=str, required=True, help="Path to save the resulting CFs .npy file")
    parser.add_argument("--n_cfs", type=int, required=True, help="Number of CFs to generate")

    args, unknown_params = parser.parse_known_args()

    # Parse unknown params (hyperparameters for Wachter) into a dict
    wachter_params = {}
    i = 0
    while i < len(unknown_params):
        if unknown_params[i].startswith("--"):
            key = unknown_params[i][2:]
            if (i + 1 < len(unknown_params)) and not unknown_params[i + 1].startswith("--"):
                value = unknown_params[i + 1]
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        if value.lower() == "true": value = True
                        elif value.lower() == "false": value = False
                wachter_params[key] = value
                i += 2
            else:
                i += 1
        else:
            i += 1

    log.info(f"Received Wachter params: {wachter_params}")
    log.info("Loading data...")

    try:
        query_raw = np.load(args.query)
        model = joblib.load(args.model)
        scaler = joblib.load(args.scaler)
    except FileNotFoundError as e:
        log.error(f"ERROR! File not found: {e}", exc_info=True)
        exit(1)

    # The Wachter method generates one CF at a time. We'll loop.
    all_cfs = []

    # Adapt the PyOD model to have a predict_proba method
    model_adapter = ProbaModelAdapter(model, args.threshold, scaler)

    # Reshape query if it's flat
    if query_raw.ndim == 1:
        query_raw = query_raw.reshape(1, -1)

    # --- Re-open the MLflow run ---
    with mlflow.start_run(run_id=args.mlflow_run_id):
        log.info(f"Re-opened MLflow run {args.mlflow_run_id}.")
        log.info(f"Generating {args.n_cfs} counterfactuals...")

        for i in range(args.n_cfs):
            log.info(f"--- Generating CF {i+1}/{args.n_cfs} ---")
            try:
                # Call the actual Wachter logic
                # It expects a (1, n_features) array
                counterfactual_raw, _ = wachter_recourse_genetic(
                    torch_model=model_adapter,
                    x=query_raw,
                    **wachter_params
                )

                if counterfactual_raw is not None:
                    all_cfs.append(counterfactual_raw)
                    log.info(f"Successfully generated CF {i+1}.")
                else:
                    log.warning(f"Wachter method returned None for CF {i+1}. Using original query as fallback.")
                    all_cfs.append(query_raw.squeeze()) # Fallback

            except Exception as e:
                log.error(f"ERROR during Wachter execution for CF {i+1}: {e}", exc_info=True)
                # Use original query as a fallback if generation fails
                all_cfs.append(query_raw.squeeze())

        # Convert list of CFs to a single numpy array
        final_cfs = np.array(all_cfs)

        log.info(f"Saving results ({len(final_cfs)} CFs) to {args.output}")
        try:
            np.save(args.output, final_cfs)
        except Exception as e:
            log.error(f"ERROR saving results to {args.output}: {e}")
            exit(1)

    log.info("Harness finished successfully.")


if __name__ == "__main__":
    main()
