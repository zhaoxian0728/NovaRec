"""Day 3. Full-catalog Recall@K and NDCG@K (binary relevance), per user.

Rules shared by every function here:
- Entries equal to -1 are padding (the Popularity model pads short lists). Never a hit.
- If an item appears twice in a list, only its first appearance can be a hit.
  A padding or repeated slot keeps its place in the list (ranks are not shifted up).
- A user with no relevant items gets NaN (not 0), so that the user is skipped.
- If the list is shorter than k, we use what is there.
"""
from itertools import chain

import numpy as np


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")


def _discounts(k: int) -> np.ndarray:
    """Weight of rank 1..k: 1 / log2(rank + 1)."""
    return 1.0 / np.log2(np.arange(2, k + 2))


def _hits_one_user(ranked: np.ndarray, relevant: set, k: int) -> np.ndarray:
    """Boolean array over the top-k slots: True where the slot is a real, first-time hit."""
    top = np.asarray(ranked)[:k]
    is_first = np.zeros(len(top), dtype=bool)
    is_first[np.unique(top, return_index=True)[1]] = True
    in_relevant = np.array([x in relevant for x in top.tolist()], dtype=bool)
    return in_relevant & is_first & (top >= 0)


def recall_at_k(ranked: np.ndarray, relevant: set, k: int) -> float:
    """Share of the user's relevant items found in the top k.

    ranked: item indices, best first. relevant: set of held-out positive item indices.
    Divides by the FULL number of relevant items (not capped at k).
    """
    _check_k(k)
    if len(relevant) == 0:
        return float("nan")
    return float(_hits_one_user(ranked, relevant, k).sum() / len(relevant))


def ndcg_at_k(ranked: np.ndarray, relevant: set, k: int) -> float:
    """NDCG@k = DCG / IDCG, with binary relevance.

    In plain words:
    1. Each hit earns points: 1 / log2(rank + 1), so higher ranks earn more.
    2. DCG is the sum of those points over the top k.
    3. IDCG is the best possible DCG: min(|relevant|, k) hits at ranks 1, 2, 3, ...
    4. NDCG = DCG / IDCG, between 0 and 1 (1 = perfect order).
    5. Example: one relevant item at rank 3 -> DCG = 1/log2(4) = 0.5, IDCG = 1,
       so NDCG = 0.5.
    """
    _check_k(k)
    if len(relevant) == 0:
        return float("nan")
    disc = _discounts(k)
    hits = _hits_one_user(ranked, relevant, k)
    dcg = disc[: len(hits)][hits].sum()
    idcg = disc[: min(len(relevant), k)].sum()
    return float(dcg / idcg)


def _hit_matrix(ranked: np.ndarray, relevant_list: list, k: int):
    """Return (hits [n, min(k, K)] bool, sizes [n] = number of relevant items per user)."""
    _check_k(k)
    ranked = np.asarray(ranked, dtype=np.int64)
    n = ranked.shape[0]
    if n != len(relevant_list):
        raise ValueError("ranked and relevant_list must have the same number of users")
    top = ranked[:, :k]
    sizes = np.array([len(r) for r in relevant_list], dtype=np.int64)

    rel_items = np.fromiter(
        chain.from_iterable(relevant_list), dtype=np.int64, count=int(sizes.sum())
    )
    n_items = max(int(top.max(initial=0)), int(rel_items.max(initial=0))) + 1
    rows = np.arange(n, dtype=np.int64)
    # int64 on purpose: keys reach about 60,000 users * 300,000 items = 1.8e10,
    # far above the int32 limit (2.1e9), which would silently wrap around.
    rel_keys = np.sort(np.repeat(rows, sizes) * n_items + rel_items)
    rec_keys = rows[:, None] * n_items + top
    valid = top >= 0  # padding (-1) is never a hit (also stops -1 matching the row above)
    in_relevant = np.isin(rec_keys, rel_keys) & valid

    # Repeats: sort each row (stable), mark entries equal to their left neighbour.
    order = np.argsort(top, axis=1, kind="stable")
    sorted_top = np.take_along_axis(top, order, axis=1)
    dup_sorted = np.zeros(top.shape, dtype=bool)
    dup_sorted[:, 1:] = sorted_top[:, 1:] == sorted_top[:, :-1]
    is_dup = np.zeros(top.shape, dtype=bool)
    np.put_along_axis(is_dup, order, dup_sorted, axis=1)
    return in_relevant & ~is_dup, sizes


def recall_at_k_batch(ranked: np.ndarray, relevant_list: list, k: int) -> np.ndarray:
    """Recall@k for every user. ranked: int [n_users, K]; one relevant set per user.

    Returns float64 [n_users]; NaN for users with no relevant items.
    """
    hits, sizes = _hit_matrix(ranked, relevant_list, k)
    out = np.full(len(sizes), np.nan)
    has = sizes > 0
    out[has] = hits[has].sum(axis=1) / sizes[has]
    return out


def ndcg_at_k_batch(ranked: np.ndarray, relevant_list: list, k: int) -> np.ndarray:
    """NDCG@k for every user (see ndcg_at_k). NaN for users with no relevant items."""
    hits, sizes = _hit_matrix(ranked, relevant_list, k)
    disc = _discounts(k)
    dcg = (hits * disc[: hits.shape[1]]).sum(axis=1)
    ideal_total = np.concatenate([[0.0], np.cumsum(disc)])  # ideal_total[m] = best DCG with m hits
    idcg = ideal_total[np.minimum(sizes, k)]
    out = np.full(len(sizes), np.nan)
    has = sizes > 0
    out[has] = dcg[has] / idcg[has]
    return out


def mean_ignoring_nan(scores: np.ndarray) -> tuple[float, int]:
    """Average of per-user scores, skipping NaN users. Returns (mean, users counted)."""
    scores = np.asarray(scores, dtype=np.float64)
    n_used = int(np.count_nonzero(~np.isnan(scores)))
    if n_used == 0:
        return float("nan"), 0
    return float(np.nanmean(scores)), n_used
