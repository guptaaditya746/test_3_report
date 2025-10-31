import numpy as np
import logging
from sklearn.metrics import roc_curve
from typing import Tuple, Optional, Dict

# Import from your other package files
from comte_core import OptimizedSearch, BruteForceSearch
from comte_utils import plot_explanation  # <-- IMPORT from utils

log = logging.getLogger(__name__)


class CoMTE:
    def __init__(
        self,
        model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        mode: str = "opt",
        silent: bool = True,
        **kwargs
    ):
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.mode = mode
        self.silent = silent
        self.kwargs = kwargs

        self.threshold = self._compute_adaptive_threshold()

    def _compute_adaptive_threshold(self) -> float:
        # ... (this code is fine) ...
        try:
            scores = self.model.decision_function(self.X_train)
            if len(np.unique(self.y_train)) == 2:
                fpr, tpr, thresholds = roc_curve(self.y_train, scores)
                optimal_idx = np.argmax(tpr - fpr)
                return thresholds[optimal_idx]
            else:
                return np.percentile(scores, 95)
        except:
            scores = self.model.decision_function(self.X_train)
            return np.percentile(scores, 95)

    def explain(
        self,
        x: np.ndarray,
        target_class: Optional[int] = None,
        return_metadata: bool = False,
        savefig: Optional[str] = None,
        **kwargs
    ):
        """Generate counterfactual explanation."""
        if self.mode == "opt":
            explainer = OptimizedSearch(
                self.model,
                self.X_train,
                self.y_train,
                silent=self.silent,
                **self.kwargs
            )
        else:
            explainer = BruteForceSearch(
                self.model,
                self.X_train,
                self.y_train,
                silent=self.silent,
                **self.kwargs
            )

        # Always get metadata if plotting is requested
        get_meta = return_metadata or (savefig is not None)

        # Combine init kwargs with call-time kwargs
        explain_params = {**self.kwargs, **kwargs}

        result = explainer.explain(
            x,
            target_class=target_class,
            threshold=self.threshold,
            return_metadata=get_meta,
            **explain_params
        )

        if savefig:
            if get_meta:
                cf, pred, metadata = result
                # Call the utility function
                plot_explanation(x, cf, metadata, savefig)
            else:
                log.warning("Cannot savefig, metadata was not returned.")

        # Return what the user originally asked for
        if return_metadata:
            return result
        else:
            return result[0], result[1]  # Return (cf, pred)

    def estimate_stability(
        self,
        x: np.ndarray,
        optim: str = "gp",
        eps: Optional[float] = None,
        n_calls: int = 50,
    ) -> Tuple[float, np.ndarray]:
        # ... (this code is fine) ...
        if self.mode == "opt":
            explainer = OptimizedSearch(
                self.model,
                self.X_train,
                self.y_train,
                silent=self.silent,
                **self.kwargs
            )
        else:
            explainer = BruteForceSearch(
                self.model,
                self.X_train,
                self.y_train,
                silent=self.silent,
                **self.kwargs
            )

        return explainer.local_lipschitz_estimate(
            x, optim=optim, eps=eps, n_calls=n_calls
        )
