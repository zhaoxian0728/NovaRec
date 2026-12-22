"""Day 8. MMR + optional rules on the ranked top-100 -> final top-10.

Plain words
-----------
* MMR (Maximal Marginal Relevance) builds the top-k one item at a time. Each step it picks the
  item with the best mix of "the ranker likes it" and "it does not look like what is already
  chosen":  i* = argmax_{i not in S} [ lam * s_hat_i - (1-lam) * max_{j in S} cos(c_i, c_j) ].
  s_hat = ranker score min-max scaled per user to [0, 1]; c = item content vector.
  lam = 1.0 means no re-ranking (pure ranker order).
* Rules (after MMR): category cap (at most `cap` items per leaf category in the top k) and a
  cold floor (if the top k has no cold item but the list has one, the best cold item takes
  slot k).

Every function works on POSITIONS into one user's list in ranker order (0 = ranker's best).
So "earlier in the input" = better ranker score, which is also the tie-break.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

_CHUNK = 2048   # users per block in mmr_batch: ~100 MB of float32 for 100 items x 128 dims


def _unit(v: np.ndarray) -> np.ndarray:
    """L2-normalise the last axis in float32. An all-zero vector stays zero (cosine 0)."""
    v = np.asarray(v, dtype=np.float32)
    n = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return v / np.where(n == 0, np.float32(1), n)


def _minmax(s: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-row min-max scaling over valid entries to [0, 1]; all-equal rows -> 0."""
    lo = np.where(valid, s, np.inf).min(axis=-1, keepdims=True).astype(np.float32)
    hi = np.where(valid, s, -np.inf).max(axis=-1, keepdims=True).astype(np.float32)
    span = hi - lo
    flat = ~(span > 0)                      # also true for rows with no valid entry
    out = (s - np.where(flat, 0, lo)) / np.where(flat, np.float32(1), span)
    return np.where(flat | ~valid, np.float32(0), out).astype(np.float32)


def mmr(scores: np.ndarray, content: np.ndarray, k: int = 10, lam: float = 0.85) -> np.ndarray:
    """One user. scores [m] in ranker order, content [m, d] (row i = item i).

    Returns the positions (into the input) of the chosen top-k, best first.
    """
    s = np.asarray(scores, dtype=np.float32)
    m = len(s)
    s_hat = _minmax(s, np.ones(m, dtype=bool))
    u = _unit(content)
    lam32 = np.float32(lam)
    w = np.float32(1) - lam32
    chosen = np.zeros(m, dtype=bool)
    maxcos = None                           # nothing chosen yet: the cosine term is 0
    picks = []
    for _ in range(min(k, m)):
        obj = lam32 * s_hat - (w * maxcos if maxcos is not None else np.float32(0))
        obj = np.where(chosen, -np.inf, obj)
        j = int(np.argmax(obj))             # first maximum = earlier item wins a tie
        picks.append(j)
        chosen[j] = True
        sim = (u * u[j]).sum(axis=-1)       # cosine of every item to the new pick
        maxcos = sim if maxcos is None else np.maximum(maxcos, sim)
    return np.array(picks, dtype=np.int64)


def mmr_batch(scores: np.ndarray, idx: np.ndarray, content: np.ndarray, k: int = 10,
              lam: float = 0.85, chunk: int = _CHUNK) -> np.ndarray:
    """Many users at once; same result as `mmr` per user.

    scores [n, m] ranker scores in ranker order; idx [n, m] item rows of `content`
    (-1 = padding, always at the end); content [n_items, d].
    Returns positions [n, k]; -1 where a user has fewer than k items.
    """
    scores = np.asarray(scores, dtype=np.float32)
    idx = np.asarray(idx)
    n, m = idx.shape
    out = np.full((n, k), -1, dtype=np.int64)
    lam32 = np.float32(lam)
    w = np.float32(1) - lam32
    rows = np.arange(min(chunk, n))
    for a in range(0, n, chunk):
        ix = idx[a:a + chunk]
        b = len(ix)
        valid = ix >= 0
        s_hat = _minmax(np.where(valid, scores[a:a + chunk], 0), valid)
        u = _unit(content[np.clip(ix, 0, None)])                       # [b, m, d]
        chosen = ~valid                                                # padding never picked
        maxcos = None
        for step in range(min(k, m)):
            obj = lam32 * s_hat - (w * maxcos if maxcos is not None else np.float32(0))
            obj = np.where(chosen, -np.inf, obj)
            j = np.argmax(obj, axis=1)
            ok = np.isfinite(obj[rows[:b], j])                         # False = list used up
            out[a:a + b, step] = np.where(ok, j, -1)
            chosen[rows[:b], j] = True
            sim = (u * u[rows[:b], j][:, None, :]).sum(axis=-1)
            maxcos = sim if maxcos is None else np.maximum(maxcos, sim)
    return out


def full_order(top: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Whole list per user: the top positions first, then every other valid position in
    ranker order. top [n, k] (-1 = none), valid [n, m] -> positions [n, m], -1 padding.
    No position is lost or repeated."""
    top = np.asarray(top)
    m = valid.shape[1]
    key = np.where(valid, top.shape[1] + np.arange(m), 10 * m + np.arange(m)).astype(np.int64)
    r, c = np.nonzero(top >= 0)
    key[r, top[r, c]] = c                                              # top items come first
    order = np.argsort(key, axis=1, kind="stable")
    return np.where(np.take_along_axis(valid, order, axis=1), order, -1)


def apply_rules(ranked_idx, leaf_cat, is_cold, cap: int = 3, cold_floor: bool = True,
                k: int = 10):
    """Category cap + cold floor for ONE user.

    ranked_idx: the user's whole list as positions into the ranker order (e.g. MMR order),
      valid positions only. leaf_cat / is_cold: indexed by position. Leaf 0 = unknown, never
      capped. A lower position = a better ranker score.
    Returns (new list of positions, info). The new list holds the same items: the new top k,
    then the rest in input order. info: filled (top k had to use skipped items),
    cold_swapped, cold_blocked (a cold item was missing but none fitted the cap).
    """
    order = [int(p) for p in ranked_idx]
    info = {"filled": False, "cold_swapped": False, "cold_blocked": False}

    # Category cap: walk down the list; skip an item whose leaf already has `cap` items.
    top, skipped, count = [], [], Counter()
    for p in order:
        if len(top) == k:
            break
        c = int(leaf_cat[p])
        if c != 0 and count[c] >= cap:
            skipped.append(p)
            continue
        top.append(p)
        count[c] += c != 0
    if len(top) < k and skipped:            # not enough items fit: top up in list order
        top += skipped[:k - len(top)]
        info["filled"] = True

    # Cold floor: best cold item (lowest position) into slot k, if the cap still holds.
    if cold_floor and len(top) == k and not any(is_cold[p] for p in top):
        in_top = set(top)
        cold = sorted(p for p in order if is_cold[p] and p not in in_top)
        if cold:
            base = top[:k - 1]
            cnt = Counter(int(leaf_cat[p]) for p in base if leaf_cat[p] != 0)
            fit = [p for p in cold if leaf_cat[p] == 0 or cnt[int(leaf_cat[p])] < cap]
            if fit:
                top = base + [fit[0]]
                info["cold_swapped"] = True
            else:
                info["cold_blocked"] = True

    in_top = set(top)
    return np.array(top + [p for p in order if p not in in_top], dtype=np.int64), info
