import numpy as np
import logging
from rich.logging import RichHandler
import mlflow
import multiprocessing
from multiprocessing import Pool, cpu_count
from functools import partial, lru_cache
from sklearn.neighbors import KDTree
from sklearn.ensemble import GradientBoostingRegressor as SklearnGBR
from skopt import gp_minimize, gbrt_minimize
from sklearn.metrics import roc_curve
from typing import Tuple, List, Optional, Set, Dict, Any
import matplotlib.pyplot as plt
import hashlib
from sklearn.preprocessing import (
    StandardScaler,
)

log = logging.getLogger(__name__)


class GradientBoostingRegressor(SklearnGBR):
    """
    A wrapper for scikit-learn's GradientBoostingRegressor to make it compatible
    with the `gbrt_minimize` function from `scikit-optimize`.

    The `gbrt_minimize` function may incorrectly pass a `return_std` argument
    to the regressor's `predict` method, which causes a TypeError. This wrapper
    implements a `predict` method that accepts and ignores this argument.
    """

    def predict(self, X, return_std=False):
        return super().predict(X)


class BaseExplanation:
    def __init__(
        self,
        clf,
        X: np.ndarray,
        labels: np.ndarray,
        silent: bool = True,
        num_distractors: int = 2,
        dont_stop: bool = False,
        threads: int = None,
    ):
        self.clf = clf
        self.X = X.astype(np.float32)  # Memory efficient
        self.labels = labels.astype(np.int8)  # Memory efficient
        self.silent = silent
        self.num_distractors = num_distractors
        self.dont_stop = dont_stop

        self.n_samples, self.n_features = X.shape

        # Adaptive thread count
        self.threads = threads if threads else self._determine_optimal_threads()

        # Precompute statistics
        self.feature_min = np.min(self.X, axis=0).astype(np.float32)
        self.feature_max = np.max(self.X, axis=0).astype(np.float32)
        self.feature_std = np.std(self.X, axis=0).astype(np.float32)
        self.feature_mean = np.mean(self.X, axis=0).astype(np.float32)
        self.feature_ranges = self.feature_max - self.feature_min

        # Caching
        self._prediction_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0

        self.tree = None
        self.per_class_trees = None
        self.per_class_indices = None

    def _determine_optimal_threads(self) -> int:
        """Determine optimal thread count based on problem size."""
        if self.n_features < 20:
            return 1
        elif self.n_features < 100:
            return min(4, cpu_count())
        else:
            return cpu_count()

    def _get_cached_score(self, x: np.ndarray) -> float:
        """Cache decision function results."""
        key = hashlib.md5(x.tobytes()).hexdigest()

        if key in self._prediction_cache:
            self._cache_hits += 1
            return self._prediction_cache[key]

        self._cache_misses += 1
        score = self.clf.decision_function(x.reshape(1, -1))[0]
        self._prediction_cache[key] = score
        return score

    def construct_per_class_trees(self):
        """Build KDTrees for each class based on correctly classified samples."""
        if self.per_class_trees is not None:
            return
        self.per_class_trees = {}
        self.per_class_indices = {}

        preds = self.clf.predict(self.X)
        classes = np.unique(self.labels)

        for c in classes:
            true_positive_mask = (self.labels == c) & (preds == c)
            idxs = np.where(true_positive_mask)[0]
            self.per_class_indices[c] = idxs

            if len(idxs) > 0:
                self.per_class_trees[c] = KDTree(self.X[idxs])
            else:
                self.per_class_trees[c] = None
                logging.warning(f"No true positives for class {c}")

    def construct_tree(self):
        """Build KDTree for all samples."""
        if self.tree is not None:
            return
        self.tree = KDTree(self.X)

    def _get_distractors(
        self, x_test: np.ndarray, target_class, n_distractors=None
    ) -> List[np.ndarray]:
        """Get nearest neighbors from target class as distractors."""
        self.construct_per_class_trees()
        if n_distractors is None:
            n_distractors = self.num_distractors

        tree = self.per_class_trees.get(target_class, None)
        if tree is None or len(self.per_class_indices[target_class]) == 0:
            logging.warning(f"No distractors available for class {target_class}")
            return []

        k = min(n_distractors, len(self.per_class_indices[target_class]))
        dist, ind = tree.query(x_test.reshape(1, -1), k=k)
        distractors = [self.X[self.per_class_indices[target_class][i]] for i in ind[0]]
        return distractors

    def local_lipschitz_estimate(
        self,
        x: np.ndarray,
        optim: str = "gp",
        eps: Optional[float] = None,
        bound_type: str = "box",
        clip: bool = True,
        n_calls: int = 100,
        njobs: int = -1,
        verbose: bool = False,
        n_neighbors: Optional[int] = None,
    ) -> Tuple[float, np.ndarray]:
        """Estimate local Lipschitz constant for explanation stability."""
        if n_neighbors is not None and self.tree is None:
            self.construct_tree()

        # Compute search bounds
        if eps is None:
            lwr = self.feature_min.copy()
            upr = self.feature_max.copy()
        elif bound_type == "box":
            lwr = (x - eps).astype(np.float32)
            upr = (x + eps).astype(np.float32)
        elif bound_type == "box_std":
            lwr = (x - eps * self.feature_std).astype(np.float32)
            upr = (x + eps).astype(np.float32)
        else:
            raise ValueError(f"Unknown bound_type: {bound_type}")

        if clip:
            lwr = np.clip(lwr, self.feature_min, self.feature_max)
            upr = np.clip(upr, self.feature_min, self.feature_max)

        orig_cf, _, _ = self.explain(x, return_metadata=False)
        orig_explanation = set(np.where(np.abs(orig_cf - x) > 1e-5)[0])

        if verbose:
            logging.info(f"Original explanation: {orig_explanation}")

        def lipschitz_ratio(y):
            """Compute explanation change / input distance ratio."""
            # Ensure y is a numpy array with correct dtype/shape (gp_minimize may pass a list)
            y_arr = np.asarray(y, dtype=np.float32)
            # If y_arr is 1D and doesn't match x shape, try to reshape to x.shape
            if y_arr.ndim == 1 and y_arr.shape != x.shape:
                try:
                    y_arr = y_arr.reshape(x.shape)
                except Exception:
                    # fallback: broadcast/truncate/pad to match shape if necessary
                    y_arr = np.resize(y_arr, x.shape).astype(np.float32)

            new_cf, _, _ = self.explain(y_arr, return_metadata=False)
            new_explanation = set(np.where(np.abs(new_cf - y_arr) > 1e-5)[0])

            exp_distance = len(orig_explanation.symmetric_difference(new_explanation))
            input_distance = np.linalg.norm(x - y_arr)

            if input_distance < 1e-10:
                return 0

            ratio = exp_distance * -1e9 / input_distance
            if verbose:
                logging.info(f"Ratio: {ratio:.4f}")
            return ratio

        min_ratio = 0
        worst_case = x.copy()

        if n_neighbors is not None:
            _, indices = self.tree.query(x.reshape(1, -1), k=n_neighbors)
            for idx in indices[0]:
                y = self.X[idx]
                ratio = lipschitz_ratio(y)
                if ratio < min_ratio:
                    min_ratio = ratio
                    worst_case = y
        elif optim == "gp":
            bounds = [(l, u) for l, u in zip(lwr, upr)]
            res = gp_minimize(
                lipschitz_ratio,
                bounds,
                n_calls=n_calls,
                verbose=verbose,
                n_jobs=njobs,
                random_state=42,
            )
            min_ratio, worst_case = res["fun"], np.array(res["x"])
        elif optim == "gbrt":
            bounds = [(l, u) for l, u in zip(lwr, upr)]
            res = gbrt_minimize(
                lipschitz_ratio,
                bounds,
                n_calls=n_calls,
                verbose=verbose,
                n_jobs=njobs,
                random_state=42,
            )
            min_ratio, worst_case = res["fun"], np.array(res["x"])
        elif optim == "random":
            for _ in range(n_calls):
                y = np.random.uniform(lwr, upr).astype(np.float32)
                ratio = lipschitz_ratio(y)
                if ratio < min_ratio:
                    min_ratio = ratio
                    worst_case = y
        else:
            raise ValueError(f"Unknown optimization method: {optim}")

        return min_ratio, worst_case


class BruteForceSearch(BaseExplanation):
    def __init__(
        self,
        clf,
        X: np.ndarray,
        labels: np.ndarray,
        silent: bool = True,
        max_changes: int = 10,  # BruteForceSearch needs this
        **kwargs,  # Catch all other kwargs
    ):
        """
        Initializes the BruteForceSearch explainer.
        It accepts arbitrary **kwargs to be compatible with the CoMTE factory,
        but only passes relevant arguments to the parent BaseExplanation.
        """
        # Pass only BaseExplanation's expected arguments to super().__init__
        super().__init__(
            clf,
            X,
            labels,
            silent=silent,
            num_distractors=kwargs.get("num_distractors", 2),
            dont_stop=kwargs.get("dont_stop", False),
            threads=kwargs.get("threads", None),
        )
        self.max_changes = max_changes  # Store max_changes for BruteForceSearch.explain

    def _find_best_feature_vectorized(
        self, x_test: np.ndarray, distractor: np.ndarray, threshold: float
    ) -> Optional[int]:
        """VECTORIZED feature evaluation - 5-10x faster than sequential."""

        base_score = self._get_cached_score(x_test)

        # Find candidate features efficiently
        candidate_mask = distractor != x_test
        candidate_indices = np.where(candidate_mask)[0]

        if len(candidate_indices) == 0:
            return None

        # Create all modifications at once - SINGLE batch prediction
        n_candidates = len(candidate_indices)
        X_candidates = np.tile(x_test, (n_candidates, 1))
        X_candidates[np.arange(n_candidates), candidate_indices] = distractor[
            candidate_indices
        ]

        # Batch prediction - HUGE speedup
        scores = self.clf.decision_function(X_candidates)

        # Find best improvement
        best_idx = np.argmin(
            scores
        )  # Find the feature that results in the lowest score
        if (
            scores[best_idx] >= base_score
        ):  # If best score is not an improvement (reduction)
            return None

        best_feature = candidate_indices[best_idx]

        if not self.silent:
            logging.info(f"Best feature: {best_feature}, score: {scores[best_idx]:.4f}")

        return best_feature

    def explain(
        self,
        x_test: np.ndarray,
        target_class: Optional[int] = None,
        threshold: Optional[float] = None,
        max_changes: int = 10,
        return_metadata: bool = False,
    ) -> Tuple[np.ndarray, int]:
        """Generate counterfactual via vectorized brute force search."""
        if target_class is None:
            target_class = 0

        if threshold is None:
            scores = self.clf.decision_function(self.X)
            threshold = np.percentile(scores, 95)

        distractors = self._get_distractors(x_test, target_class)
        if not distractors:
            logging.warning("No distractors found")

            return x_test, self.clf.predict(x_test.reshape(1, -1))[0], {}

        x_modified = x_test.copy()
        explanation_features = []
        history = []
        best_distractor = None

        for distractor in distractors:
            changes = 0
            temp_modified = x_test.copy()
            temp_features = []

            while changes < self.max_changes:  # Use self.max_changes
                score_before = self._get_cached_score(temp_modified)
                best_feature = self._find_best_feature_vectorized(
                    temp_modified, distractor, threshold
                )

                if best_feature is None:
                    break

                temp_modified[best_feature] = distractor[best_feature]
                temp_features.append(best_feature)
                changes += 1

                score_after = self._get_cached_score(temp_modified)
                history.append(
                    {
                        "iteration": len(history),
                        "feature_changed": best_feature,
                        "score_before": score_before,
                        "score_after": score_after,
                        "threshold": threshold,
                    }
                )

                if score_after <= threshold:
                    if not self.dont_stop:
                        x_modified = temp_modified.copy()
                        explanation_features = temp_features.copy()
                        best_distractor = distractor
                        break

        pred_label = self.clf.predict(x_modified.reshape(1, -1))[0]

        if return_metadata:
            metadata = {
                "explanation_features": explanation_features,
                "distractor": best_distractor,
                "history": history,
                "num_changes": len(explanation_features),
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
            }
            return x_modified, pred_label, metadata

        return x_modified, pred_label


class OptimizedSearch(BaseExplanation):
    def __init__(
        self,
        clf,
        X: np.ndarray,
        labels: np.ndarray,
        silent=True,
        num_distractors=2,
        dont_stop=False,
        threads=None,
        max_changes=10,
        n_calls=50,
        reg_weight=0.1,
        optim_method="gp",
    ):
        super().__init__(clf, X, labels, silent, num_distractors, dont_stop, threads)
        self.max_changes = max_changes
        self.n_calls = n_calls
        self.reg_weight = reg_weight
        self.optim_method = optim_method
        self.backup = BruteForceSearch(
            clf,
            X,
            labels,
            silent=silent,
            max_changes=max_changes,
            num_distractors=num_distractors,
            dont_stop=dont_stop,
            threads=threads,
        )

    def _discrete_loss(
        self,
        feature_mask: np.ndarray,
        x_orig: np.ndarray,
        distractor: np.ndarray,
        threshold: float,
    ) -> float:
        """Loss function with sparsity regularization."""
        x_candidate = x_orig.copy()
        active_features = np.where(feature_mask >= 0.5)[0]

        if len(active_features) > 0:
            x_candidate[active_features] = distractor[active_features]

        score = self._get_cached_score(x_candidate)
        num_changes = len(active_features)
        sparsity_penalty = self.reg_weight * max(0, num_changes - self.max_changes)
        score_loss = max(0, score - threshold)  # Hinge loss: we want score <= threshold

        return score_loss + sparsity_penalty

    def _prune_explanation(
        self,
        explanation: Set[int],
        x_test: np.ndarray,
        distractor: np.ndarray,
        threshold: float,
        max_features: Optional[int] = None,
    ) -> Set[int]:
        """
        Optimized pruning to find a minimal subset of features from the given explanation
        that makes the instance normal (score <= threshold).
        It prioritizes features that most effectively reduce the anomaly score.
        """
        if max_features is None:
            max_features = len(explanation)

        if max_features == 0:
            return set()

        pruned_explanation = set()
        # Convert to list for ordered iteration and removal
        # Sorting ensures deterministic behavior for features with equal impact
        explanation_list = sorted(list(explanation))

        x_modified = x_test.copy()
        current_score = self._get_cached_score(x_modified)

        # If the original instance is already normal, no explanation is needed
        if current_score <= threshold:
            return set()  # Return empty set as no changes are needed

        # Iteratively add features from the explanation_list that reduce the score
        # until the threshold is met or max_features are added.

        # This loop will run at most `len(explanation_list)` times.
        # In each iteration, we select one feature to add to `pruned_explanation`.
        for _ in range(min(max_features, len(explanation_list))):
            best_feature_to_add = None
            max_score_reduction = -float("inf")  # We want to maximize score reduction

            # Evaluate each remaining feature's impact
            # Create a temporary list of features that are not yet in pruned_explanation
            candidate_features_for_this_step = [
                f for f in explanation_list if f not in pruned_explanation
            ]

            if not candidate_features_for_this_step:
                break  # No more features to try

            # To avoid repeated score calculations for x_modified, we can calculate the score
            # for each candidate feature added to the current x_modified state.
            for feature_idx in candidate_features_for_this_step:
                temp_x = x_modified.copy()
                temp_x[feature_idx] = distractor[feature_idx]

                score_if_added = self._get_cached_score(temp_x)
                reduction = (
                    current_score - score_if_added
                )  # How much did the score decrease?

                if reduction > max_score_reduction:
                    max_score_reduction = reduction
                    best_feature_to_add = feature_idx

            if (
                best_feature_to_add is not None and max_score_reduction > 0
            ):  # Only add if it actually reduces the score
                pruned_explanation.add(best_feature_to_add)
                x_modified[best_feature_to_add] = distractor[best_feature_to_add]
                current_score = self._get_cached_score(
                    x_modified
                )  # Update current score

                if current_score <= threshold:
                    break  # Achieved normality, stop adding features
            else:
                break  # No feature can further reduce the score or no features left to try

        return pruned_explanation

    def explain(
        self,
        x_test: np.ndarray,
        target_class: Optional[int] = None,
        threshold: Optional[float] = None,
        max_changes: Optional[int] = None,
        n_calls: Optional[int] = None,
        return_metadata: bool = False,
        **kwargs,
    ) -> Tuple[np.ndarray, int, Dict]:
        """Generate counterfactual via optimized search with pruning."""
        if target_class is None:
            target_class = 0
        if max_changes is None:
            max_changes = self.max_changes
        if n_calls is None:
            n_calls = self.n_calls
        if threshold is None:
            scores = self.clf.decision_function(self.X)
            threshold = np.percentile(scores, 95)

        distractors = self._get_distractors(x_test, target_class)
        if not distractors:
            logging.warning("No distractors, using backup brute force")
            return self.backup.explain(
                x_test, target_class, threshold, max_changes, return_metadata
            )

        best_candidate = x_test.copy()
        best_score = float(
            "inf"
        )  # Initialize with a very high score to find the minimum
        best_explanation = set()
        best_distractor = None
        history = []

        # We need to know if MLflow is active
        is_mlflow_active = mlflow.active_run() is not None

        for dist_idx, distractor in enumerate(distractors):
            candidate_features = np.where(distractor != x_test)[0]

            if len(candidate_features) == 0:
                continue

            bounds = [(0.0, 1.0)] * len(candidate_features)

            # Use a class or dict to track iteration, as 'nonlocal' can be tricky
            call_tracker = {"count": 0}

            def objective(mask_continuous):
                call_tracker["count"] += 1  # Increment iteration

                mask_binary = np.array([int(m >= 0.5) for m in mask_continuous])

                # --- 1. Compute all objectives ---
                x_candidate = x_test.copy()
                active_features = candidate_features[np.where(mask_binary >= 0.5)[0]]

                if len(active_features) > 0:
                    x_candidate[active_features] = distractor[active_features]

                score = self._get_cached_score(x_candidate)
                num_changes = len(active_features)

                # Objective 1: Validity
                validity_loss = max(0, score - threshold)

                # Objective 2: Sparsity
                sparsity_loss = num_changes

                # Objective 3: Proximity (L1 norm)
                proximity_loss = np.linalg.norm(x_candidate - x_test, ord=1)

                # Scalarized loss for the optimizer
                sparsity_penalty = self.reg_weight * max(
                    0, num_changes - self.max_changes
                )
                scalar_loss = validity_loss + sparsity_penalty

                # --- 2. Log to MLflow ---
                if is_mlflow_active:
                    try:
                        mlflow.log_metrics(
                            {
                                f"cf_{dist_idx}_validity_loss": validity_loss,
                                f"cf_{dist_idx}_sparsity_loss": sparsity_loss,
                                f"cf_{dist_idx}_proximity_loss": proximity_loss,
                                f"cf_{dist_idx}_scalar_loss": scalar_loss,
                            },
                            step=call_tracker["count"],
                        )
                    except Exception as e:
                        # Log a warning once to avoid spamming
                        if call_tracker["count"] == 1:
                            log.warning(f"MLflow logging failed in objective: {e}")

                return scalar_loss

            if self.optim_method == "gp":
                res = gp_minimize(
                    objective,
                    bounds,
                    n_calls=n_calls,
                    random_state=42,
                    verbose=False,
                    n_jobs=min(4, cpu_count()),
                )
            elif self.optim_method == "gbrt":
                # Explicitly provide a base_estimator to avoid version incompatibility issues
                # between skopt and sklearn where the default regressor is not recognized.
                gbrt_estimator = GradientBoostingRegressor(
                    loss="quantile", n_estimators=30, random_state=42
                )
                res = gbrt_minimize(
                    objective,
                    bounds,
                    n_calls=n_calls,
                    base_estimator=gbrt_estimator,
                    random_state=42,
                    verbose=False,
                    n_jobs=min(4, cpu_count()),
                )
            elif self.optim_method == "random":
                best_loss = float("inf")
                best_x = None
                for _ in range(n_calls):
                    x_rand = np.random.uniform(0, 1, len(bounds))
                    loss = objective(x_rand)
                    if loss < best_loss:
                        best_loss = loss
                        best_x = x_rand
                res = {"fun": best_loss, "x": best_x}
            else:
                raise ValueError(f"Unknown optimization method: {self.optim_method}")

            optimal_mask = [int(m >= 0.5) for m in res["x"]]
            explanation = set(
                candidate_features[i] for i, v in enumerate(optimal_mask) if v == 1
            )

            explanation = self._prune_explanation(
                explanation, x_test, distractor, threshold, max_features=max_changes
            )

            candidate = x_test.copy()
            for feature in explanation:
                candidate[feature] = distractor[feature]

            candidate_score = self._get_cached_score(candidate)

            history.append(
                {
                    "distractor_idx": dist_idx,
                    "explanation": {np.int64(i) for i in explanation},
                    "score": candidate_score,
                    "num_changes": len(explanation),
                }
            )

            # We want the candidate with the LOWEST score (most normal)
            # that is also valid (below threshold). If multiple are valid,
            # the one with the lowest score is preferred.
            if candidate_score < best_score:
                best_score = candidate_score
                best_candidate = candidate
                best_explanation = explanation
                best_distractor = distractor

        if not self.silent:
            logging.info(
                f"Best explanation features: {{ {', '.join(map(str, sorted(list(best_explanation))))} }}"
            )
            logging.info(f"Best score: {best_score:.4f} (threshold: {threshold:.4f})")

        pred_label = self.clf.predict(best_candidate.reshape(1, -1))[0]

        if return_metadata:
            metadata = {
                "explanation_features": list(best_explanation),
                "distractor": (
                    best_distractor.tolist() if best_distractor is not None else None
                ),
                "history": history,
                "num_changes": len(best_explanation),
                "final_score": best_score,
                "optimization_method": self.optim_method,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
            }
            return best_candidate, pred_label, metadata

        return best_candidate, pred_label, {}
