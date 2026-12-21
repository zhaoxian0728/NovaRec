"""Beyond-accuracy metrics on top-10 lists. -1 padding is skipped everywhere.

- intra-list diversity: 1 - mean pairwise cosine of the content vectors in one list
  (0 = all items look the same, 1 = totally different).
- distinct leaf categories per list; cold share (per user, then averaged); catalog coverage.
"""
from pathlib import Path

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def intra_list_diversity(item_vecs: np.ndarray) -> float:
    """1 - mean pairwise cosine among the list's L2-normalised vectors. < 2 vectors -> NaN."""
    v = np.asarray(item_vecs, dtype=np.float64)
    if len(v) < 2:
        return float("nan")
    return float(intra_list_diversity_batch(v[None], np.ones((1, len(v)), dtype=bool))[0])


def intra_list_diversity_batch(vecs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """vecs [n, k, d], valid [n, k] bool -> diversity per list, NaN if fewer than 2 valid.

    For unit vectors, sum of pairwise cosines = (|sum v|^2 - m) / 2, so no k x k matrix needed.
    """
    v = _unit(np.asarray(vecs, dtype=np.float64)) * valid[..., None]
    m = valid.sum(axis=1)
    total = (v.sum(axis=1) ** 2).sum(axis=1)               # |sum v|^2
    out = np.full(len(m), np.nan)
    ok = m >= 2
    out[ok] = 1.0 - (total[ok] - m[ok]) / (m[ok] * (m[ok] - 1))
    return out


def distinct_leaf_categories(recs: np.ndarray, leaf_cat: np.ndarray, k: int = 10) -> np.ndarray:
    """Number of different leaf categories in each user's top k. Leaf id 0 = unknown: not counted."""
    top = np.asarray(recs)[:, :k]
    leaf = np.where(top >= 0, leaf_cat[np.clip(top, 0, None)], 0)
    s = np.sort(leaf, axis=1)
    new = np.ones(s.shape, dtype=bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    return (new & (s != 0)).sum(axis=1)


def cold_share(ranked: np.ndarray, cold_mask: np.ndarray, k: int) -> float:
    """Per-user cold share, averaged over users.

    For each user: cold items / valid (non -1) items in their top k. A user with no valid
    items gets NaN and is skipped (np.nanmean). All users count equally, however short the list.
    """
    top = np.asarray(ranked)[:, :k]
    valid = top >= 0
    n_valid = valid.sum(axis=1)
    cold = (cold_mask[np.clip(top, 0, None)] & valid).sum(axis=1)
    share = np.full(len(top), np.nan)
    share[n_valid > 0] = cold[n_valid > 0] / n_valid[n_valid > 0]
    if np.isnan(share).all():
        return float("nan")
    return float(np.nanmean(share))


def catalog_coverage(all_lists: np.ndarray, catalog_size: int) -> float:
    """Distinct items recommended to anyone / number of items in the catalog."""
    a = np.asarray(all_lists)
    return float(len(np.unique(a[a >= 0])) / catalog_size)


def beyond_accuracy(recs, window: str, cold_mask: np.ndarray, catalog_size: int, k: int = 10,
                    features_dir: str | Path = "artifacts/features") -> dict:
    """All four numbers for top-k lists. `window` is T0/T1/T2: the SAME cutoff as the slices.

    Rows of content.npy / categories.npz follow the shared item_index.json, like `recs`.
    """
    d = Path(features_dir) / window
    content = np.load(d / "content.npy")
    leaf = np.load(d / "categories.npz")["leaf"]
    top = np.asarray(recs)[:, :k]
    valid = top >= 0
    div = intra_list_diversity_batch(content[np.clip(top, 0, None)], valid)
    return {
        "diversity": float(np.nanmean(div)) if (~np.isnan(div)).any() else float("nan"),
        "distinct_leaf": float(distinct_leaf_categories(top, leaf, k).mean()),
        "cold_share": cold_share(top, cold_mask, k),
        "coverage": catalog_coverage(top, catalog_size),
    }
