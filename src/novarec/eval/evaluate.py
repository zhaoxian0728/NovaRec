"""One evaluation entry point used by EVERY model (fairness, CLAUDE.md rule 2).

evaluate(recs, targets, slice_of_item, cfg) -> EvalResult with Recall@100, Recall@10, NDCG@10 for
slices all / cold / longtail / warm (+ no_positive_history if present), with bootstrap CIs.
A user with no target in a slice is skipped for that slice (NaN), never counted as 0.
All metric maths lives in `metrics.py`; the slice labels come from `split.item_slices`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_ci, paired_bootstrap_diff
from .metrics import ndcg_at_k_batch, recall_at_k_batch

UNSTABLE_BELOW = 1000   # fewer cold users than this -> cold numbers are flagged unstable
BASE_SLICES = ("all", "cold", "longtail", "warm")


@dataclass
class EvalResult:
    table: pd.DataFrame                                   # one row per (slice, metric)
    per_user: dict = field(default_factory=dict)          # (slice, metric) -> float array, NaN kept
    n_users: dict = field(default_factory=dict)           # slice -> users with a target there
    user_ids: object = None
    cfg_eval: dict = field(default_factory=dict)          # bootstrap settings, reused by compare


def _slice_array(slice_of_item, size: int) -> np.ndarray:
    """item index -> slice name as an object array ('' = unknown item)."""
    arr = np.full(size, "", dtype=object)
    for i, s in dict(slice_of_item).items():
        if int(i) < size:
            arr[int(i)] = s
    return arr


def _metric_specs(cfg: dict):
    k_ret, k_rank = cfg["eval"]["k_retrieval"], cfg["eval"]["k_rank"]
    return [(f"Recall@{k_ret}", recall_at_k_batch, k_ret),
            (f"Recall@{k_rank}", recall_at_k_batch, k_rank),
            (f"NDCG@{k_rank}", ndcg_at_k_batch, k_rank)], k_ret


def evaluate(recs, targets, slice_of_item, cfg: dict, user_ids=None) -> EvalResult:
    """Score ranked lists.

    recs: int [n_users, K] item indices, best first; -1 = padding (passed to metrics as is).
    targets: list (one set of item indices per user, same row order as recs).
    slice_of_item: item index -> "cold"/"longtail"/"warm"/"no_positive_history".
    """
    recs = np.asarray(recs, dtype=np.int64)
    specs, k_ret = _metric_specs(cfg)
    if recs.ndim != 2 or len(recs) != len(targets):
        raise ValueError(f"recs must be [n_users, K] with one target set per user; got "
                         f"{recs.shape} and {len(targets)} target sets")
    n_pad = int((recs[:, :k_ret] < 0).any(axis=1).sum())
    if recs.shape[1] < k_ret:
        raise ValueError(f"recs has {recs.shape[1]} columns but Recall@{k_ret} needs at least "
                         f"{k_ret}. {n_pad} of {len(recs)} users have padding (-1) in the columns "
                         f"given. Ask the model for k={k_ret}.")
    if n_pad:
        print(f"note: {n_pad} of {len(recs)} users have -1 padding in their top {k_ret}; "
              f"padding is never a hit.")

    size = max(int(recs.max(initial=0)), max((max(t, default=0) for t in targets), default=0),
               max((int(i) for i in dict(slice_of_item)), default=0)) + 1
    sl = _slice_array(slice_of_item, size)
    slices = list(BASE_SLICES) + (["no_positive_history"]
                                  if (sl == "no_positive_history").any() else [])

    ev, rows, per_user, n_users = cfg["eval"], [], {}, {}
    for s in slices:
        if s == "all":
            rel = [set(t) for t in targets]
        else:
            rel = [{i for i in t if sl[i] == s} for t in targets]
        for name, fn, k in specs:
            scores = fn(recs, rel, k)                 # NaN where the user has no target here
            per_user[(s, name)] = scores
            n = int((~np.isnan(scores)).sum())
            n_users[s] = n
            mean, lo, hi = bootstrap_ci(scores, ev["bootstrap_samples"], ev["ci_level"],
                                        cfg["seed"])
            rows.append({"slice": s, "metric": name, "n_users": n, "mean": mean,
                         "ci_lo": lo, "ci_hi": hi,
                         "unstable": s == "cold" and n < UNSTABLE_BELOW})
    table = pd.DataFrame(rows)
    print("users per slice: " + ", ".join(f"{s}={n_users[s]}" for s in slices))
    if n_users["cold"] < UNSTABLE_BELOW:
        print(f"WARNING: cold slice has only {n_users['cold']} users (< {UNSTABLE_BELOW}): "
              f"cold numbers are UNSTABLE.")
    return EvalResult(table, per_user, n_users, user_ids, dict(ev, seed=cfg["seed"]))


def compare(a: EvalResult, b: EvalResult) -> pd.DataFrame:
    """Paired difference A minus B per slice and metric, with its bootstrap CI.

    Both results must cover the same users in the same order.
    """
    if len(a.table) != len(b.table) or a.per_user.keys() != b.per_user.keys():
        raise ValueError("compare: the two results do not have the same slices/metrics")
    key0 = next(iter(a.per_user))
    if len(a.per_user[key0]) != len(b.per_user[key0]):
        raise ValueError(f"compare: different number of users "
                         f"({len(a.per_user[key0])} vs {len(b.per_user[key0])})")
    if a.user_ids is not None and b.user_ids is not None \
            and not np.array_equal(np.asarray(a.user_ids), np.asarray(b.user_ids)):
        raise ValueError("compare: user_ids differ; both results must use the same users "
                         "in the same order")
    ev, rows = a.cfg_eval, []
    for (s, m), sa in a.per_user.items():
        sb = b.per_user[(s, m)]
        if not np.array_equal(np.isnan(sa), np.isnan(sb)):
            raise ValueError(f"compare: users with a target differ in slice '{s}' "
                             f"(different users or targets)")
        mean, lo, hi = paired_bootstrap_diff(sa, sb, ev["bootstrap_samples"], ev["ci_level"],
                                             ev["seed"])
        rows.append({"slice": s, "metric": m, "n_users": int((~np.isnan(sa)).sum()),
                     "mean_diff": mean, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)
