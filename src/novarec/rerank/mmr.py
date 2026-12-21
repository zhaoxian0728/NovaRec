"""Day 8. MMR + optional rules on the ranked top-100 -> final top-10.

MMR: i* = argmax_{i not in S} [ lam * s_hat_i - (1-lam) * max_{j in S} cos(c_i, c_j) ], s_hat min-max per user.
lam=1.0 means no re-ranking. Rules: category cap (<=3 per leaf category), cold exposure floor
(if no cold item in top-10 but one in the 100, swap best cold into slot 10).
"""
import numpy as np


def mmr(scores: np.ndarray, content: np.ndarray, k: int = 10, lam: float = 0.85) -> np.ndarray:
    raise NotImplementedError("Day 8")


def apply_rules(ranked_idx, leaf_cat, is_cold, cap: int = 3, cold_floor: bool = True):
    raise NotImplementedError("Day 8")
