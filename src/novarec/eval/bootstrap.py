"""Day 3. Resample USERS (1000x). Paired CI of the difference between two models."""
import numpy as np


def bootstrap_ci(per_user_scores: np.ndarray, n: int = 1000, level: float = 0.95, seed: int = 0):
    raise NotImplementedError("Day 3")


def paired_bootstrap_diff(scores_a: np.ndarray, scores_b: np.ndarray, n: int = 1000,
                          level: float = 0.95, seed: int = 0):
    """Same users for both models. Return (mean_diff, lo, hi)."""
    raise NotImplementedError("Day 3")
