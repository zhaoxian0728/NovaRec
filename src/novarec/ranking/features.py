"""Ranker feature builder: one row of numbers per (user, candidate item).

HARD RULE: every statistic reads only events with ts < as_of (unix seconds). The first line of
build_ranker_table drops everything else, and tests/ranking/test_ranker_*.py check it.
Never uses average_rating, rating_number or review text. Missing values stay NaN; features are float32.

Plain words
-----------
* positive = an interaction with label 1. history = a user's positives with ts < as_of.
* cold item = its GLOBAL first review (items.first_ts) is >= as_of. For a cold item the table only
  says "cold"; its future first_ts is never shown (age is NaN).
* cat_id = the first category level that varies between items (the root "Sports & Outdoors" is
  removed). Ids come from one sorted list of category NAMES in `items`, so they mean the same in
  every window (the per-window ids in categories.npz do not, so they are not used).
* leaf = the deepest category, identified by its full path ("Gloves" sits under many parents).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

DAY = 86_400                # seconds
RECENT_DAYS = 30
COS_CHUNK = 1_000_000       # rows per block when computing cosines (keeps memory small)

# The ranker's inputs, in order. xgb_ranker.py and the scripts import this; `y` is never a feature.
FEATURE_COLS = (
    # retrieval (copied from the candidates file)
    "tt_score", "rank", "content_cos",
    # item
    "item_log_pos", "item_pos_30d", "item_age_days", "is_cold", "cat_id",
    # user
    "user_hist_len", "user_days_since_last", "user_mean_log_pop",
    # user x item
    "cat_share", "last_item_cos",
)


def _path(v) -> tuple:
    """Category list -> tuple of names; None / NaN / empty -> ()."""
    if v is None or isinstance(v, (float, int)):
        return ()
    return tuple(str(x) for x in v)


def category_codes(items: pd.DataFrame):
    """Per row of `items`: (cat_id float32, NaN = unknown; leaf code int64, -1 = unknown).

    cat_id = position of the level-2 name in a sorted list of all such names in `items`. The
    root is the most common first name; it is removed when a path starts with it, so a path that
    lacks the root still lands on its level-2 name. Depends on names only, never on time.
    """
    n = len(items)
    cat = np.full(n, np.nan, dtype=np.float32)
    leaf = np.full(n, -1, dtype=np.int64)
    if "categories" not in items or n == 0:
        return cat, leaf
    paths = [_path(v) for v in items["categories"]]
    firsts = Counter(p[0] for p in paths if p)
    if not firsts:
        return cat, leaf
    root = firsts.most_common(1)[0][0]
    stripped = [p[1:] if p and p[0] == root else p for p in paths]
    level2 = [p[0] if p else None for p in stripped]
    vocab = {c: i for i, c in enumerate(sorted({c for c in level2 if c is not None}))}
    cat[:] = [vocab.get(c, np.nan) for c in level2]
    full = np.array(["\x1f".join(p) if p else "" for p in paths], dtype=object)
    codes, _ = pd.factorize(full)
    leaf[:] = codes
    leaf[full == ""] = -1
    return cat, leaf


def _row_cos(content: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dot product of content rows a[k] and b[k] (unit vectors, so = cosine), in blocks."""
    out = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), COS_CHUNK):
        e = s + COS_CHUNK
        out[s:e] = np.einsum("ij,ij->i", content[a[s:e]], content[b[s:e]])
    return out


def build_ranker_table(candidates, interactions, items, as_of: float, labels=None,
                       content=None, item_index=None) -> pd.DataFrame:
    """Features for every (user, item) row of `candidates`, as of `as_of` (unix seconds).

    candidates: user_id, item_id and optionally rank, tt_score, content_cos.
    interactions: user_id, item_id, ts, label. items: item_id, optionally first_ts (GLOBAL) and
    categories. content: that window's content.npy; item_index: item_id -> row (item_index.json).
    labels: (user_id, item_id) positives of the label window -> adds y (1/0, int8).
    Returns user_id, item_id, FEATURE_COLS (float32) [, y], same rows and order as candidates.
    Anything not provided (content, categories, first_ts, a retrieval column) gives NaN.
    """
    as_of = float(as_of)
    # The as-of rule: nothing below reads `interactions` again.
    past = interactions.loc[interactions["ts"] < as_of, ["user_id", "item_id", "ts", "label"]]
    pos = past[past["label"] == 1]
    n_rows = len(candidates)
    nan = np.full(n_rows, np.nan, dtype=np.float32)
    feats = {}

    # ---------------------------------------------------------------- retrieval
    for col in ("tt_score", "rank", "content_cos"):
        feats[col] = candidates[col].to_numpy(np.float32) if col in candidates else nan.copy()

    # ---------------------------------------------------------------- ids -> integers
    cand_u = candidates["user_id"].to_numpy()
    cand_i = candidates["item_id"].to_numpy()
    item_keys = pd.Index(pd.unique(np.concatenate([
        items["item_id"].to_numpy(dtype=object), pos["item_id"].to_numpy(dtype=object),
        cand_i.astype(object)])))
    n_it = len(item_keys)
    ci = item_keys.get_indexer(cand_i)                  # candidate -> item code
    pi = item_keys.get_indexer(pos["item_id"])          # history row -> item code
    user_keys = pd.Index(pd.unique(cand_u))
    n_u = len(user_keys)
    uc = user_keys.get_indexer(cand_u)                  # candidate -> user code
    pu = user_keys.get_indexer(pos["user_id"])          # -1 = user not among the candidates

    # ---------------------------------------------------------------- item features
    pos_ts = pos["ts"].to_numpy(np.float64)
    n_pos = np.bincount(pi, minlength=n_it)
    recent = pos_ts >= as_of - RECENT_DAYS * DAY
    n_recent = np.bincount(pi[recent], minlength=n_it)
    log_pos = np.log1p(n_pos)
    feats["item_log_pos"] = log_pos[ci]
    feats["item_pos_30d"] = n_recent[ci]

    rows_in_items = item_keys.get_indexer(items["item_id"])
    first_ts = np.full(n_it, np.nan)
    if "first_ts" in items:
        first_ts[rows_in_items] = items["first_ts"].to_numpy(np.float64)
    ft = first_ts[ci]
    known = ~np.isnan(ft)
    cold = known & (ft >= as_of)
    feats["is_cold"] = np.where(known, cold, np.nan)
    feats["item_age_days"] = np.where(known & ~cold, (as_of - ft) / DAY, np.nan)  # hides future ts

    cat_rows, leaf_rows = category_codes(items)
    cat_id = np.full(n_it, np.nan, dtype=np.float32)
    leaf = np.full(n_it, -1, dtype=np.int64)
    cat_id[rows_in_items], leaf[rows_in_items] = cat_rows, leaf_rows
    feats["cat_id"] = cat_id[ci]

    # ---------------------------------------------------------------- user features
    mine = pu >= 0
    hu, hi = pu[mine], pi[mine]                         # history of candidate users only
    hist_len = np.bincount(hu, minlength=n_u).astype(np.float64)
    feats["user_hist_len"] = hist_len[uc]
    au = user_keys.get_indexer(past["user_id"])
    last_ts = pd.Series(past["ts"].to_numpy(np.float64)[au >= 0]).groupby(au[au >= 0]).max()
    last = np.full(n_u, np.nan)
    last[last_ts.index.to_numpy()] = last_ts.to_numpy()
    feats["user_days_since_last"] = ((as_of - last) / DAY)[uc]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_pop = np.bincount(hu, weights=log_pos[hi], minlength=n_u) / hist_len
    feats["user_mean_log_pop"] = mean_pop[uc]           # 0/0 -> NaN (no history)

    # ---------------------------------------------------------------- user x item
    n_leaf = int(leaf.max()) + 1 if len(leaf) else 0
    hl = leaf[hi]
    keys, counts = np.unique(hu[hl >= 0] * n_leaf + hl[hl >= 0], return_counts=True)
    cl = leaf[ci]
    ckey = uc.astype(np.int64) * n_leaf + cl
    same = np.zeros(n_rows)                             # history items in the candidate's leaf
    if len(keys):
        at = np.clip(np.searchsorted(keys, ckey), 0, len(keys) - 1)
        same = np.where(keys[at] == ckey, counts[at], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = same / hist_len[uc]
    feats["cat_share"] = np.where((cl >= 0) & (hist_len[uc] > 0), share, np.nan)

    cos = nan.copy()
    if content is not None and item_index is not None and len(hu):
        content = np.asarray(content)
        crow = np.full(n_it, -1, dtype=np.int64)
        idx_ids = pd.Index(list(item_index.keys()))
        at_keys = item_keys.get_indexer(idx_ids)
        ok = at_keys >= 0
        crow[at_keys[ok]] = np.fromiter(item_index.values(), dtype=np.int64,
                                        count=len(item_index))[ok]
        nonzero = np.einsum("ij,ij->i", content, content) > 0
        crow[(crow >= 0) & ~nonzero[np.maximum(crow, 0)]] = -1     # empty text -> unknown
        # Most recent positive per user; a tie in time goes to the largest item_id.
        h = pd.DataFrame({"u": hu, "i": hi, "ts": pos_ts[mine],
                          "iid": pos["item_id"].to_numpy()[mine]})
        h = h.sort_values(["ts", "iid"], kind="mergesort").drop_duplicates("u", keep="last")
        last_item = np.full(n_u, -1, dtype=np.int64)
        last_item[h["u"].to_numpy()] = h["i"].to_numpy()
        a = crow[ci]
        li = last_item[uc]
        b = np.where(li >= 0, crow[np.maximum(li, 0)], -1)
        good = (a >= 0) & (b >= 0)
        cos[good] = _row_cos(content, a[good], b[good])
    feats["last_item_cos"] = cos

    # ---------------------------------------------------------------- output
    out = pd.DataFrame({"user_id": cand_u, "item_id": cand_i})
    for col in FEATURE_COLS:
        out[col] = np.asarray(feats[col], dtype=np.float32)
    if labels is not None:
        lab = labels[labels["label"] == 1] if "label" in labels else labels
        lu = user_keys.get_indexer(lab["user_id"])
        li = item_keys.get_indexer(lab["item_id"])
        ok = (lu >= 0) & (li >= 0)
        lkey = lu[ok].astype(np.int64) * n_it + li[ok]
        out["y"] = np.isin(uc.astype(np.int64) * n_it + ci, lkey).astype(np.int8)
    return out
