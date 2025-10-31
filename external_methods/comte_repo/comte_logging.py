"""
MLflow logging utilities for COMTE optimization tracking.
Handles all multi-objective metrics logging and diagnostics.
"""

import logging
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
import json

logger = logging.getLogger(__name__)


class ComteMLflowLogger:
    """Centralized MLflow logging for COMTE experiments"""

    def __init__(self, mlflow_run_id: str):
        self.mlflow_run_id = mlflow_run_id
        self.cf_histories = {}
        self.global_metrics = []

        if mlflow_run_id:
            mlflow.set_tracking_uri("../../mlruns")

    def log_cf_iteration(
        self,
        cf_idx: int,
        iteration: int,
        metrics: Dict[str, float],
        params: Dict[str, Any] = None,
    ):
        """Log per-iteration metrics for a single CF"""
        if not self.mlflow_run_id:
            return

        try:

            # Log all objective metrics with CF context
            metrics_to_log = {
                f"cf_{cf_idx}_iteration": iteration,
                f"cf_{cf_idx}_loss": metrics.get("loss", 0),
                f"cf_{cf_idx}_sparsity": metrics.get("sparsity", 0),
                f"cf_{cf_idx}_validity": metrics.get("validity", 0),
                f"cf_{cf_idx}_proximity": metrics.get("proximity", 0),
                f"cf_{cf_idx}_robustness": metrics.get("robustness", 0),
            }

            mlflow.log_metrics(metrics_to_log, step=iteration)

            # Track for later aggregation
            self.global_metrics.append(
                {"cf_idx": cf_idx, "iteration": iteration, **metrics}
            )

            if cf_idx not in self.cf_histories:
                self.cf_histories[cf_idx] = []
            self.cf_histories[cf_idx].append(metrics)

        except Exception as e:
            logger.warning(f"Failed to log CF {cf_idx} iteration {iteration}: {e}")

    def log_cf_completion(
        self,
        cf_idx: int,
        final_metrics: Dict[str, float],
        time_taken: float,
        num_changes: int,
    ):
        """Log final metrics for a completed CF"""
        if not self.mlflow_run_id:
            return

        try:
            with mlflow.start_run(run_id=self.mlflow_run_id):
                mlflow.log_metrics(
                    {
                        f"cf_{cf_idx}_final_loss": final_metrics.get("loss", 0),
                        f"cf_{cf_idx}_final_sparsity": final_metrics.get("sparsity", 0),
                        f"cf_{cf_idx}_final_validity": final_metrics.get("validity", 0),
                        f"cf_{cf_idx}_final_proximity": final_metrics.get(
                            "proximity", 0
                        ),
                        f"cf_{cf_idx}_final_robustness": final_metrics.get(
                            "robustness", 0
                        ),
                        f"cf_{cf_idx}_time_seconds": time_taken,
                        f"cf_{cf_idx}_num_changes": num_changes,
                    },
                    step=cf_idx,
                )

                # Set quality tag
                self._set_cf_quality_tag(cf_idx, final_metrics, num_changes)

        except Exception as e:
            logger.warning(f"Failed to log CF {cf_idx} completion: {e}")

    def _set_cf_quality_tag(
        self, cf_idx: int, metrics: Dict[str, float], num_changes: int
    ):
        """Tag CF quality based on metrics"""
        validity = metrics.get("validity", 0)
        sparsity = metrics.get("sparsity", float("inf"))

        if validity > 0.8 and sparsity < 5:
            quality = "HIGH"
        elif validity > 0.5:
            quality = "MEDIUM"
        elif validity > 0:
            quality = "LOW"
        else:
            quality = "FAILED"

        mlflow.set_tag(f"cf_{cf_idx}_quality", quality)
        mlflow.set_tag(
            f"cf_{cf_idx}_sparsity_level",
            "low" if sparsity < 3 else "medium" if sparsity < 7 else "high",
        )

    def log_search_space_exploration(
        self, cf_idx: int, iteration: int, x_candidates: List[np.ndarray]
    ):
        """Log parameter exploration statistics"""
        if not self.mlflow_run_id or len(x_candidates) == 0:
            return

        try:
            candidates_array = np.array(x_candidates)

            with mlflow.start_run(run_id=self.mlflow_run_id):
                for param_idx in range(candidates_array.shape[1]):
                    param_values = candidates_array[:, param_idx]

                    mlflow.log_metrics(
                        {
                            f"cf_{cf_idx}_param_{param_idx}_mean": float(
                                np.mean(param_values)
                            ),
                            f"cf_{cf_idx}_param_{param_idx}_std": float(
                                np.std(param_values)
                            ),
                            f"cf_{cf_idx}_param_{param_idx}_min": float(
                                np.min(param_values)
                            ),
                            f"cf_{cf_idx}_param_{param_idx}_max": float(
                                np.max(param_values)
                            ),
                        },
                        step=iteration,
                    )

        except Exception as e:
            logger.warning(f"Failed to log search space exploration: {e}")

    def save_cf_optimization_history(self, cf_idx: int):
        """Save per-CF optimization history as CSV artifact"""
        if not self.mlflow_run_id or cf_idx not in self.cf_histories:
            return

        try:
            df = pd.DataFrame(self.cf_histories[cf_idx])
            history_file = f"tmp/cf_{cf_idx}_optimization_history.csv"
            Path("tmp").mkdir(exist_ok=True)
            df.to_csv(history_file, index=False)

            with mlflow.start_run(run_id=self.mlflow_run_id):
                mlflow.log_artifact(
                    history_file, artifact_path="optimization_histories"
                )

            logger.info(f"Saved CF {cf_idx} optimization history to {history_file}")

        except Exception as e:
            logger.warning(f"Failed to save CF {cf_idx} history: {e}")

    def save_global_optimization_summary(self):
        """Save complete optimization summary across all CFs"""
        if not self.mlflow_run_id or not self.global_metrics:
            return

        try:
            df = pd.DataFrame(self.global_metrics)

            # Overall summary
            summary_file = "tmp/global_optimization_summary.csv"
            summary = df.groupby("cf_idx")[
                ["loss", "sparsity", "validity", "proximity", "robustness"]
            ].agg(["mean", "min", "max", "std"])
            summary.to_csv(summary_file)

            # Convergence analysis
            convergence_file = "tmp/convergence_analysis.csv"
            convergence_data = []

            for cf_idx in df["cf_idx"].unique():
                cf_data = df[df["cf_idx"] == cf_idx]
                initial_loss = cf_data.iloc[0]["loss"]
                final_loss = cf_data.iloc[-1]["loss"]

                convergence_data.append(
                    {
                        "cf_idx": cf_idx,
                        "initial_loss": initial_loss,
                        "final_loss": final_loss,
                        "total_improvement": initial_loss - final_loss,
                        "improvement_rate": (initial_loss - final_loss) / len(cf_data),
                        "iterations": len(cf_data),
                    }
                )

            convergence_df = pd.DataFrame(convergence_data)
            convergence_df.to_csv(convergence_file, index=False)

            # Log artifacts
            with mlflow.start_run(run_id=self.mlflow_run_id):
                mlflow.log_artifact(summary_file, artifact_path="optimization_summary")
                mlflow.log_artifact(
                    convergence_file, artifact_path="optimization_summary"
                )

                # Log convergence metrics
                mlflow.log_metrics(
                    {
                        "global_avg_improvement": float(
                            convergence_df["total_improvement"].mean()
                        ),
                        "global_avg_improvement_rate": float(
                            convergence_df["improvement_rate"].mean()
                        ),
                        "total_iterations": int(df.shape[0]),
                    }
                )

            logger.info("Saved global optimization summary")

        except Exception as e:
            logger.warning(f"Failed to save global summary: {e}")

    def log_optimization_metadata(self, cf_idx: int, metadata: Dict[str, Any]):
        """Log metadata from COMTE explanation"""
        if not self.mlflow_run_id:
            return

        try:
            with mlflow.start_run(run_id=self.mlflow_run_id):
                # Log numeric values
                if "num_changes" in metadata:
                    mlflow.log_metric(
                        f"cf_{cf_idx}_num_changes", metadata["num_changes"]
                    )
                if "final_score" in metadata:
                    mlflow.log_metric(
                        f"cf_{cf_idx}_final_score", metadata["final_score"]
                    )
                if "cache_hits" in metadata:
                    mlflow.log_metric(f"cf_{cf_idx}_cache_hits", metadata["cache_hits"])
                if "cache_misses" in metadata:
                    mlflow.log_metric(
                        f"cf_{cf_idx}_cache_misses", metadata["cache_misses"]
                    )

                # Log explanation features
                if "explanation_features" in metadata:
                    features = metadata["explanation_features"]
                    mlflow.set_tag(
                        f"cf_{cf_idx}_features_changed",
                        f"{len(features)} features: {features[:5]}",
                    )

        except Exception as e:
            logger.warning(f"Failed to log optimization metadata: {e}")


def log_comte_diagnostics_to_mlflow(
    cf_idx: int, metadata: Dict[str, Any], threshold: float, mlflow_run_id: str = None
):
    """
    Top-level function to log all COMTE diagnostics.
    Called after each CF generation.
    """
    if not mlflow_run_id:
        return

    try:
        logger.info(f"Logging diagnostics for CF {cf_idx}")

        # Basic metrics
        mlflow.log_metrics(
            {
                f"cf_{cf_idx}_explanation_size": len(
                    metadata.get("explanation_features", [])
                ),
                f"cf_{cf_idx}_threshold": threshold,
                f"cf_{cf_idx}_final_score": metadata.get("final_score", 0),
            },
            step=cf_idx,
        )

        # Cache efficiency
        cache_hits = metadata.get("cache_hits", 0)
        cache_misses = metadata.get("cache_misses", 0)
        total = cache_hits + cache_misses

        if total > 0:
            cache_hit_rate = cache_hits / total
            mlflow.log_metric(
                f"cf_{cf_idx}_cache_hit_rate", cache_hit_rate, step=cf_idx
            )

        # Log history if available
        history = metadata.get("history", [])
        if history:
            logger.info(f"  Generated {len(history)} feature change attempts")

            # Sample history points for visualization
            if len(history) > 0:
                first_change = history[0].get("score_after", history[0].get("score"))
                last_change = history[-1].get("score_after", history[-1].get("score"))

                mlflow.log_metrics(
                    {
                        f"cf_{cf_idx}_first_change_score": first_change,
                        f"cf_{cf_idx}_last_change_score": last_change,
                    },
                    step=cf_idx,
                )

    except Exception as e:
        logger.warning(f"Failed to log diagnostics for CF {cf_idx}: {e}")
