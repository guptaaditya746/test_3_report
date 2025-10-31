from abc import ABC, abstractmethod


class BaseCounterfactualMethod(ABC):
    """
    This is the abstract "Rulebook" class that all method adapters must follow.
    It ensures the Experiment Runner can treat all methods identically.
    """

    def __init__(self, env_bundle: dict):
        """
        Initializes the adapter with the core "environment" components.

        Args:
            env_bundle (dict): The dictionary containing the model, scaler,
                               threshold, and config loaded by DataManager.
        """
        self.env = env_bundle  # Store the whole bundle for easy access
        self.model = env_bundle["model"]
        self.scaler = env_bundle["scaler"]
        self.threshold = env_bundle["threshold"]
        self.config = env_bundle["config"]

    @abstractmethod
    def generate(self, raw_query, n_cfs, **params):
        """
        Generates counterfactuals. Must follow the 'raw-in, raw-out' contract.

        This is the only method the Experiment Runner will call.

        Args:
            raw_query (np.ndarray): The single raw anomaly instance to explain.
            n_cfs (int): The number of counterfactuals to generate.
            **params: A dictionary of method-specific hyperparameters from config.yaml.

        Returns:
            np.ndarray: An array of shape (n_cfs, n_features) containing the
                        *raw* counterfactuals.
        """
        pass
