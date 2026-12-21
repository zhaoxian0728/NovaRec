"""Day 2. Item content features: category path + TF-IDF(title+features+description) -> 128-d SVD.

Fit TF-IDF/SVD on TRAIN-period items only; then transform every eligible item. L2-normalise.
Never use average_rating, rating_number or review text.
"""
import numpy as np


def build_item_features(items, train_item_ids, cfg: dict):
    """Return (content_matrix [n_items, 128] float32 L2-normalised, item_index dict, fitted objects)."""
    raise NotImplementedError("Day 2")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)
