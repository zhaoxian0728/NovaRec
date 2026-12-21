"""Day 3. Full-catalog Recall@K and NDCG@K (binary relevance), per user."""
import numpy as np


def recall_at_k(ranked: np.ndarray, relevant: set, k: int) -> float:
    """ranked: item indices best-first. relevant: set of held-out positive item indices."""
    raise NotImplementedError("Day 3")


def ndcg_at_k(ranked: np.ndarray, relevant: set, k: int) -> float:
    """DCG = sum_{r<=K} rel_r / log2(r+1); divide by ideal DCG."""
    raise NotImplementedError("Day 3")
