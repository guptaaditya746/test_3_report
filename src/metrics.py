import numpy as np
from sklearn.metrics import pairwise_distances


def calculate_validity(model, scaler, threshold, cfs_list_raw):
    """
    Checks what percentage of counterfactuals are valid (i.e., "normal").
    """
    # Correct way to check for an empty numpy array
    if cfs_list_raw.size == 0:
        return 0.0

    # Scale the raw counterfactuals to be model-ready
    cfs_list_scaled = scaler.transform(cfs_list_raw)

    # Get the anomaly scores from the model
    scores = model.decision_function(cfs_list_scaled)

    # Check how many scores are below the "anomaly" threshold
    count_below_threshold = np.sum(scores <= threshold)

    # Return the percentage
    return count_below_threshold / len(cfs_list_raw)


def calculate_proximity(query_raw, cfs_list_raw):
    """
    Calculates the average Euclidean distance between the query and the CFs.
    """
    # Correct way to check for an empty numpy array
    if cfs_list_raw.size == 0:
        return np.inf

    # Calculate all pairwise distances and get the mean
    distances = pairwise_distances(
        query_raw.reshape(1, -1), cfs_list_raw, metric="euclidean"
    )
    return np.mean(distances)


def calculate_sparsity(query_raw, cfs_list_raw, tol=1e-5):
    """
    Calculates the average number of features changed per counterfactual.
    """
    # Correct way to check for an empty numpy array
    if cfs_list_raw.size == 0:
        return 0.0  # No features changed if no CFs were generated

    # Ensure query_raw is a 1D array for easy broadcasting
    query_1d = query_raw.reshape(-1)

    # Calculate the absolute difference
    # This creates a 2D array of shape (n_cfs, n_features)
    diffs = np.abs(cfs_list_raw - query_1d)

    # Count features that changed more than the tolerance
    # This creates a 2D boolean array
    features_changed = diffs > tol

    # Count 'True' values along the feature axis (axis=1)
    # This gives a 1D array of counts, one per CF
    counts_per_cf = np.sum(features_changed, axis=1)

    # Return the average number of features changed
    return np.mean(counts_per_cf)


def calculate_diversity(cfs_list_raw):
    """
    Calculates the average pairwise distance among the generated counterfactuals.
    A higher value indicates more diverse counterfactuals.
    """
    if cfs_list_raw.size == 0 or len(cfs_list_raw) <= 1:
        return 0.0  # Diversity is 0 if there are no CFs or only one CF

    # Calculate all pairwise distances between the counterfactuals
    distances = pairwise_distances(cfs_list_raw, metric="euclidean")

    # We only need the upper triangle of the distance matrix (excluding the diagonal)
    # to avoid double-counting and self-distances.
    upper_triangle_indices = np.triu_indices_from(distances, k=1)

    # If there are distances to average, calculate the mean.
    if len(upper_triangle_indices[0]) > 0:
        return np.mean(distances[upper_triangle_indices])
    else:
        return 0.0
