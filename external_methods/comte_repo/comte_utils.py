import numpy as np
import logging
import hashlib
from rich.logging import RichHandler
from sklearn.ensemble import GradientBoostingRegressor as SklearnGBR
import matplotlib.pyplot as plt
from typing import Dict, Tuple

log = logging.getLogger(__name__)

def setup_logging():
    """Configures RichHandler for beautiful logging."""
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=True)],
    )

class GradientBoostingRegressor(SklearnGBR):
    """
    A wrapper for scikit-learn's GradientBoostingRegressor to make it compatible
    with the `gbrt_minimize` function from `scikit-optimize`.
    """
    def predict(self, X, return_std=False):
        return super().predict(X)

def get_cached_score(clf, x: np.ndarray, cache: dict) -> Tuple[float, dict, int, int]:
    """
    Cache decision function results.
    Separated as a function to be shared.
    """
    hits, misses = 0, 0
    key = hashlib.md5(x.tobytes()).hexdigest()
    
    if key in cache:
        hits += 1
        score = cache[key]
    else:
        misses += 1
        score = clf.decision_function(x.reshape(1, -1))[0]
        cache[key] = score
        
    return score, cache, hits, misses

def plot_explanation(
      self,
      original: np.ndarray,
      counterfactual: np.ndarray,
      metadata: Dict,
      filepath: str
  ):
      """Optimized visualization."""
      with plt.style.context('fast'):
          fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)
          
          n_features = len(original)
          changed = metadata.get('explanation_features', [])
          
          # Only plot changed features for high-dimensional data
          if n_features > 50 and changed:
              feature_mask = sorted(changed)
              original_subset = original[feature_mask]
              cf_subset = counterfactual[feature_mask]
          else:
              feature_mask = range(min(20, n_features))
              original_subset = original[feature_mask]
              cf_subset = counterfactual[feature_mask]
          
          # Bar plot
          width = 0.35
          x_pos = np.arange(len(feature_mask))
          axes[0].bar(x_pos - width/2, original_subset, width, 
                      label='Original', alpha=0.7)
          axes[0].bar(x_pos + width/2, cf_subset, width,
                      label='Counterfactual', alpha=0.7)
          axes[0].set_xlabel('Feature Index')
          axes[0].set_ylabel('Feature Value')
          axes[0].set_title('Feature Comparison')
          axes[0].legend()
          axes[0].grid(True, alpha=0.3)
          
          plt.tight_layout()
          plt.savefig(filepath, dpi=150, bbox_inches='tight')
          plt.close(fig)
          logging.info(f"Visualization saved to {filepath}")