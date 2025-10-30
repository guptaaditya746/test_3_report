import random
import numpy as np
import logging
from rich.logging import RichHandler
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
)  # Keep for type hinting/internal use if needed
from pyod.models.base import BaseDetector  # Keep for type hinting if needed
import math
from sklearn.metrics import pairwise_distances

# --- Rich Logging Setup ---
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=True)],
)
log = logging.getLogger(__name__)


class MysuanfaEACE:
    """
    Refactored EACE implementation for integration.
    Accepts model, scaler, and query as inputs.
    Returns raw counterfactuals.
    """

    def __init__(
        self,
        model: BaseDetector,
        scaler: StandardScaler,
        x_train_raw: np.ndarray,
        threshold: float,
        params: dict,
    ):
        """
        Initializes EACE with pre-trained model, scaler, and training data stats.

        Args:
            model: The pre-trained PyOD model object.
            scaler: The pre-fitted scikit-learn scaler object.
            x_train_raw: Raw training data (needed for feature ranges).
            threshold: Anomaly decision threshold score.
            params: Dictionary of hyperparameters from config.yaml.
        """
        log.info("[bold green]Initializing EACE Algorithm (Refactored)[/bold green]")
        log.info(f"Received threshold: {threshold:.4f}")

        self.clf = model
        self.scaler = scaler
        self.x_train_raw_df = pd.DataFrame(x_train_raw)  # Convert for easy .describe()
        self.threshold = threshold
        self.params = params  # Store hyperparameters

        # Extract relevant hyperparameters with defaults
        self.maxiterations = params.get("maxiterations", 500)
        self.population_factor = params.get("population_factor", 30)  # e.g., 10 * n_cfs
        self.convergence_threshold = params.get("convergence_threshold", 1e-7)
        self.convergence_patience = params.get("convergence_patience", 20)
        # Add other EACE specific params here (e.g., weights for loss components)
        self.yloss_weight = params.get("yloss_weight", 1.0)
        self.distance_weight = params.get("distance_weight", 1.0)
        self.sparsity_weight = params.get("sparsity_weight", 0.1)
        log.info(
            f"Loss weights: yloss={self.yloss_weight}, "
            f"distance={self.distance_weight}, "
            f"sparsity={self.sparsity_weight}"
        )

        # Get feature names/indices (assuming columns 0, 1, ..., n-1)
        self.feature_names = [str(i) for i in range(x_train_raw.shape[1])]
        self.continuous_feature_names = (
            self.feature_names
        )  # Assume all continuous for now

        self.do_param_initializations()

    def biaozhunhua(self, data_raw):
        """Scales raw data using the provided scaler."""
        if isinstance(data_raw, pd.DataFrame):
            # Ensure columns match training data if it's a DataFrame
            df = data_raw.copy()
            df.columns = self.feature_names
            return self.scaler.transform(df)
        elif isinstance(data_raw, np.ndarray):
            # Handle NumPy array input
            if data_raw.ndim == 1:
                return self.scaler.transform(data_raw.reshape(1, -1))
            return self.scaler.transform(data_raw)
        else:
            raise TypeError("Input must be a pandas DataFrame or NumPy array.")

    def do_param_initializations(self):
        """Calculate feature ranges based on the raw training data."""
        self.feature_range = self.get_valid_feature_range(self.x_train_raw_df)
        log.debug("Initialized feature ranges for mutation.")

    def get_valid_feature_range(self, df):
        """Gets min/max for each feature from the raw training data."""
        stats = df.describe()
        stats_dict = stats.to_dict()
        limits_dict = {}
        for i, col_name in enumerate(self.feature_names):
            # Use index if column names aren't perfectly aligned after conversion
            col_key = col_name if col_name in stats_dict else i
            if col_key in stats_dict:
                limits_dict[col_name] = [
                    stats_dict[col_key]["min"],
                    stats_dict[col_key]["max"],
                ]
            else:
                # Fallback if describe didn't yield expected keys
                col_data = df.iloc[:, i]
                limits_dict[col_name] = [col_data.min(), col_data.max()]
        return limits_dict

    def perturb(self, population_list, query_instance_raw):
        """Initial perturbation to create the starting population."""
        perturbed_pop = np.array(population_list)
        rows, cols = perturbed_pop.shape
        for i in range(rows):
            for j in range(cols):
                feat_name = self.feature_names[j]
                # Perturb based on feature range, not current value, for wider initial spread
                min_val, max_val = self.feature_range[feat_name]
                range_width = max_val - min_val
                # Generate a random value within a fraction (e.g., +/- 10%) of the range around the original query value
                perturb_amount = random.uniform(-0.1 * range_width, 0.1 * range_width)
                perturbed_val = query_instance_raw[j] + perturb_amount
                # Clamp the value to be within the feature's valid range
                perturbed_pop[i, j] = np.clip(perturbed_val, min_val, max_val)
        return perturbed_pop

    def find_counterfactuals(self, query_instance_raw, n_cfs):
        """
        Finds counterfactuals using the genetic algorithm.
        Returns raw counterfactuals.
        """
        log.info("Starting genetic algorithm to find counterfactuals...")
        self.total_CFs = n_cfs  # Store how many we need
        self.population_size = int(self.population_factor * n_cfs)

        population = [list(query_instance_raw)] * self.population_size
        population = self.perturb(
            population, query_instance_raw
        )  # Initial random population

        iterations = 0
        previous_best_loss = np.inf
        current_best_loss = np.inf
        stop_cnt = 0

        log.debug(
            f"Starting GA loop: Pop Size=[bold cyan]{self.population_size}[/], "
            f"Max Iter=[bold cyan]{self.maxiterations}[/], "
            f"Target CFs=[bold cyan]{n_cfs}[/]"
        )

        while iterations < self.maxiterations:
            log.debug(f"Iteration {iterations+1}/{self.maxiterations}")

            # --- Calculate Fitness ---
            # Ensure population is unique before expensive loss calculation
            population = np.unique(population, axis=0)
            log.debug(f"  Unique Population size: {len(population)}")
            if len(population) < self.total_CFs:  # Need at least enough candidates
                log.warning(
                    f"  Population collapsed to {len(population)}, refilling..."
                )
                fill_needed = self.population_size - len(population)
                refill_pop = [list(query_instance_raw)] * fill_needed
                refill_pop = self.perturb(refill_pop, query_instance_raw)
                population = np.vstack([population, refill_pop])

            # population_fitness has shape (N, 2) where columns are [index, loss]
            population_fitness = self.compute_loss(population, query_instance_raw)
            # Sort by loss (lower is better)
            population_fitness = population_fitness[population_fitness[:, 1].argsort()]

            current_best_loss = population_fitness[0, 1]
        
            # --- Detailed Logging for the Best Individual ---
            best_individual_idx = int(population_fitness[0, 0])
            best_individual_raw = population[best_individual_idx]
            best_yloss = self.compute_yloss(best_individual_raw.reshape(1, -1))[0]
            best_dist_loss = self.compute_distance_loss(best_individual_raw.reshape(1, -1), query_instance_raw)[0]
            best_sparsity_loss = self.compute_sparsity_loss(best_individual_raw.reshape(1, -1), query_instance_raw)[0]
            log.info(f"  [dim]Best individual breakdown -> yloss: {best_yloss:.4f} | dist: {best_dist_loss:.4f} | sparsity: {best_sparsity_loss:.4f}[/dim]")
            # --- End Detailed Logging ---
            
            log.info(f"  Iteration [bold yellow]{iterations+1}[/]: Best Loss = [bold green]{current_best_loss:.4f}[/]")

            # --- Check Convergence ---
            if (
                abs(previous_best_loss - current_best_loss)
                <= self.convergence_threshold
            ):
                stop_cnt += 1
                log.debug(
                    f"  Loss delta below threshold ({stop_cnt}/{self.convergence_patience})"
                )
            else:
                stop_cnt = 0  # Reset counter if loss improved significantly
            previous_best_loss = current_best_loss

            if stop_cnt >= self.convergence_patience:
                log.info(f"Convergence reached after {iterations+1} iterations.")
                break

            # --- Selection (Elitism) ---
            # Keep the top 'n_cfs' best individuals directly for the next generation
            top_members_count = min(
                self.total_CFs, len(population)
            )  # Ensure we don't exceed population size
            elite_indices = population_fitness[:top_members_count, 0].astype(int)
            new_generation_elites = population[elite_indices]
            log.debug(f"  Selected {len(new_generation_elites)} elites.")

            # --- Crossover & Mutation ---
            # Fill the rest of the population via mating
            offspring_count = self.population_size - len(new_generation_elites)
            new_generation_offspring = np.zeros((offspring_count, population.shape[1]))

            # Select parents from the better half of the current population
            # Parent pool should be larger than just elites to maintain diversity
            parent_pool_size = max(top_members_count, len(population) // 2)
            parent_indices = population_fitness[:parent_pool_size, 0].astype(int)

            if len(parent_indices) < 2:
                log.warning(
                    "  Parent pool too small for mating, filling with elites and mutations."
                )
                # Fallback: fill remaining slots by mutating elites or random perturbation
                fill_needed = self.population_size - len(new_generation_elites)
                refill_pop = [list(query_instance_raw)] * fill_needed
                refill_pop = self.perturb(
                    refill_pop, query_instance_raw
                )  # Use perturb to get diversity
                new_generation_offspring = np.array(refill_pop[:offspring_count])

            else:
                log.debug(
                    f"  Generating {offspring_count} offspring from parent pool size {len(parent_indices)}."
                )
                for i in range(offspring_count):
                    # Choose two distinct parents randomly from the pool
                    p1_idx, p2_idx = np.random.choice(parent_indices, 2, replace=False)
                    parent1 = population[p1_idx]
                    parent2 = population[p2_idx]
                    child = self.mate(parent1, parent2, query_instance_raw)
                    new_generation_offspring[i] = child

            # Combine elites and offspring for the next generation
            population = np.concatenate(
                [new_generation_elites, new_generation_offspring]
            )

            iterations += 1

        # --- Finalization ---
        if iterations == self.maxiterations:
            log.info(f"Max iterations ({self.maxiterations}) reached.")

        # Recalculate fitness for the final population and sort
        final_population_fitness = self.compute_loss(population, query_instance_raw)
        final_population_fitness = final_population_fitness[
            final_population_fitness[:, 1].argsort()
        ]

        # Select the top N counterfactuals based on the final sorted list
        final_indices = final_population_fitness[:, 0].astype(int)
        self.final_cfs_raw = population[final_indices[: self.total_CFs]]

        log.info(f"Selected final {len(self.final_cfs_raw)} counterfactuals.")
        return self.final_cfs_raw

    def compute_loss(self, cfs_raw, query_instance_raw):
        """
        Computes the overall loss for the genetic algorithm.
        Lower is better. Combines yloss and distance loss.
        """
        # 1. Y-Loss (how anomalous is the CF?)
        yloss = self.compute_yloss(cfs_raw)

        # 2. Distance Loss (how far is the CF from the original query?)
        # Use RAW distance here, as scaling would distort proximity in original space
        distance_loss = self.compute_distance_loss(cfs_raw, query_instance_raw)

        # 3. Sparsity Loss (how many features were changed?)
        sparsity_loss = self.compute_sparsity_loss(cfs_raw, query_instance_raw)

        # --- LOGGING: Log loss components for a sample individual ---
        if random.random() < 0.1: # Log for 10% of iterations to avoid spam
            sample_idx = 0
            log.debug(f"    [dim]Sample Loss Breakdown (individual {sample_idx}):[/dim]")
            log.debug(f"    [dim]  yloss component: {self.yloss_weight} * {yloss[sample_idx]:.4f} = {self.yloss_weight * yloss[sample_idx]:.4f}[/dim]")
            log.debug(f"    [dim]  dist component: {self.distance_weight} * {distance_loss[sample_idx]:.4f} = {self.distance_weight * distance_loss[sample_idx]:.4f}[/dim]")
            log.debug(f"    [dim]  sparsity component: {self.sparsity_weight} * {sparsity_loss[sample_idx]:.4f} = {self.sparsity_weight * sparsity_loss[sample_idx]:.4f}[/dim]")
            total_sample_loss = (self.yloss_weight * yloss[sample_idx]) + (self.distance_weight * distance_loss[sample_idx]) + (self.sparsity_weight * sparsity_loss[sample_idx])
            log.debug(f"    [dim]  Total sample loss: {total_sample_loss:.4f}[/dim]")
        # --- END LOGGING ---

        # Combine losses (adjust weights as needed via self.params)
        total_loss = (
            (self.yloss_weight * yloss)
            + (self.distance_weight * distance_loss)
            + (self.sparsity_weight * sparsity_loss)
        )

        # Return index and loss
        index = np.arange(len(cfs_raw)).reshape(-1, 1)
        loss_reshaped = total_loss.reshape(-1, 1)
        return np.concatenate([index, loss_reshaped], axis=1)

    def compute_yloss(self, cfs_raw):
        """Computes the anomaly score loss (needs to be below threshold)."""
        cfs_scaled = self.biaozhunhua(cfs_raw)
        scores = self.clf.decision_function(cfs_scaled)
        # This is a "Hinge Loss".
        # We want scores to be *less than* the threshold.
        # The loss is 0 if score < threshold.
        # The loss is (score - threshold) if score > threshold.
        yloss = np.maximum(0, scores - self.threshold)
        return yloss

    def compute_distance_loss(self, cfs_raw, query_instance_raw):
        """Computes Euclidean distance in the *original* feature space."""
        # Ensure query_instance_raw is 2D for distance calculation
        query_2d = query_instance_raw.reshape(1, -1)
        distances = pairwise_distances(query_2d, cfs_raw, metric="euclidean").flatten()
        return distances

    def compute_sparsity_loss(self, cfs_raw, query_instance_raw, tol=1e-5):
        """Computes the number of features changed from the query."""
        # Ensure query_instance_raw is 1D for broadcasting
        query_1d = query_instance_raw.reshape(-1)
        # Count features where the absolute difference is greater than tolerance
        features_changed = np.sum(np.abs(cfs_raw - query_1d) > tol, axis=1)
        # The loss is simply the count of changed features
        return features_changed

    def mate(self, parent1, parent2, query_instance_raw):
        """Combines two parents and applies mutation to create a child."""
        child = np.zeros_like(parent1)
        n_features = len(parent1)

        for j in range(n_features):
            # --- Blend Crossover (BLX-alpha) ---
            # This is a more effective crossover for real-valued GAs.
            # It creates a new gene in a range around the parents' genes.
            alpha = 0.5  # A common value for alpha
            p1_gene = parent1[j]
            p2_gene = parent2[j]

            # Calculate the range for the new gene
            d = abs(p1_gene - p2_gene)
            u = random.uniform(-alpha * d, (1 + alpha) * d)
            new_gene = p1_gene + u

            # --- Mutation ---
            # Add a small chance of random mutation to maintain diversity
            if random.random() < 0.1:  # 10% mutation chance
                feat_name = self.feature_names[j]
                min_val, max_val = self.feature_range[feat_name]
                new_gene = random.uniform(min_val, max_val)

            # Clamp the value to ensure it stays within the feature's valid range
            min_val, max_val = self.feature_range[self.feature_names[j]]
            child[j] = np.clip(new_gene, min_val, max_val)

        return child


# ==============================================================================
# --- Top-Level Function for Harness ---
# ==============================================================================


def run_eace(
    query_raw: np.ndarray,
    model: BaseDetector,
    scaler: StandardScaler,
    x_train_raw: np.ndarray,
    threshold: float,
    n_cfs: int,
    params: dict,
):
    """
    The main function called by harness_eace.py.

    Args:
        query_raw: The raw anomaly instance (1D numpy array).
        model: Pre-trained PyOD model object.
        scaler: Pre-fitted scaler object.
        x_train_raw: Raw training data (for feature ranges).
        threshold: Anomaly decision threshold.
        n_cfs: Number of counterfactuals to generate.
        params: Dictionary of EACE-specific hyperparameters.

    Returns:
        np.ndarray: Array of raw counterfactuals, shape (n_cfs, n_features).
    """
    log.info(f"--- Running EACE Generation ---")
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

    eace_instance = MysuanfaEACE(model, scaler, x_train_raw, threshold, params)

    # Run the genetic algorithm
    final_cfs_raw = eace_instance.find_counterfactuals(query_raw, n_cfs)

    log.info(f"--- EACE Generation Complete ---")
    return final_cfs_raw


# # Example usage (for testing this file directly, if needed)
# if __name__ == "__main__":
#     # This block is for testing ONLY. It won't run when imported by harness.
#     print("--- Testing eace_logic.py directly ---")
#     # 1. Create dummy data/model/scaler
#     dummy_x_train = np.random.rand(100, 5) * 10
#     dummy_scaler = StandardScaler().fit(dummy_x_train)
#     dummy_x_train_scaled = dummy_scaler.transform(dummy_x_train)
#     dummy_model = LOF(contamination=0.1).fit(dummy_x_train_scaled)
#     dummy_threshold = np.percentile(dummy_model.decision_scores_, 90)
#     dummy_query_raw = (np.random.rand(5) * 10) + 5 # Make it slightly outlier-ish

#     # 2. Define dummy params
#     dummy_params = {'maxiterations': 100, 'population_factor': 5} # Faster test run

#     # 3. Call the run function
#     try:
#         results = run_eace(
#             query_raw=dummy_query_raw,
#             model=dummy_model,
#             scaler=dummy_scaler,
#             x_train_raw=dummy_x_train,
#             threshold=dummy_threshold,
#             n_cfs=3,
#             params=dummy_params
#         )
#         print("\n--- Test Results ---")
#         print(f"Generated {results.shape[0]} counterfactuals:")
#         print(results)
#     except Exception as e:
#         print(f"Error during test run: {e}")
