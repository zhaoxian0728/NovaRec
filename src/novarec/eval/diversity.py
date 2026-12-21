"""Day 3. Beyond-accuracy metrics on top-10 lists."""
import numpy as np


def intra_list_diversity(item_vecs: np.ndarray) -> float:
    """1 - mean pairwise cosine among the list's L2-normalised content vectors."""
    raise NotImplementedError("Day 3")


def cold_share(ranked: np.ndarray, cold_mask: np.ndarray, k: int) -> float:
    raise NotImplementedError("Day 3")


def catalog_coverage(all_lists: np.ndarray) -> int:
    raise NotImplementedError("Day 3")
