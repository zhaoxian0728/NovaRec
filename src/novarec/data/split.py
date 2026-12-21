"""Day 2. Leakage-safe chronological split with three global cutoffs T0 < T1 < T2.

train = t < T1 ; val = [T1, T2) ; test = t >= T2 ; ranker label window for val = [T0, T1),
for test = [T1, T2). See docs/04_data_and_split_spec.md.
Validation trains before T1; the final test refits on train+val, so its cutoff is T2.

Plain words:
- cutoff C   = the moment we "freeze" what the model knows. Only events with ts < C are history.
- positive   = an interaction with label == 1 (rating >= 4, verified if configured).
- target     = a positive inside the evaluation window [lo, hi); the model must find it.
- cold       = the item's GLOBAL first review time (items.first_ts) is >= C. Never inferred from
               the windowed or subsampled interactions.
- longtail   = 1..5 positives before C.  warm = more than 5.
- no_positive_history = first_ts < C but zero POSITIVE reviews before C.
- seen       = ANY interaction before C (even a 1-star). Seen items are removed when ranking.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------------------------------- cutoffs
def compute_cutoffs(interactions: pd.DataFrame, cfg: dict) -> dict:
    """Cutoffs from the CALENDAR span of the kept window (not event counts), unix seconds.

    `cfg` may be the full config or just its `split` part.
    start = midnight (UTC) of the first day in the data; end = latest timestamp.
    T2 = end - test_frac*span ; T1 = T2 - val_frac*span ; T0 = T1 - ranker_frac*(T1 - start).
    """
    sc = cfg.get("split", cfg)
    start = int(pd.Timestamp(int(interactions["ts"].min()), unit="s").normalize().timestamp())
    end = int(interactions["ts"].max())
    span = end - start
    t2 = end - sc["test_frac_time"] * span
    t1 = t2 - sc["val_frac_time"] * span
    t0 = t1 - sc["ranker_frac_time"] * (t1 - start)
    return {"window_start": start, "T0": t0, "T1": t1, "T2": t2, "window_end": end}


def save_cutoffs(cutoffs: dict, cfg: dict, path: str | Path = "artifacts/cutoffs.json") -> Path:
    """Write the cutoffs and the fractions that produced them."""
    sc = cfg.get("split", cfg)
    out = dict(cutoffs)
    out["fractions"] = {k: sc[k] for k in ("test_frac_time", "val_frac_time", "ranker_frac_time")}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return path


# --------------------------------------------------------------------------- windows
def make_windows(interactions: pd.DataFrame, cutoffs: dict) -> dict:
    """Split interactions by time. Keys:

    train (t<T1), val [T1,T2), test (t>=T2);
    ranker_val_fit (t<T0) + ranker_val_labels [T0,T1);
    ranker_test_fit (t<T1) + ranker_test_labels [T1,T2).
    """
    t0, t1, t2 = cutoffs["T0"], cutoffs["T1"], cutoffs["T2"]
    ts = interactions["ts"]
    return {
        "train": interactions[ts < t1],
        "val": interactions[(ts >= t1) & (ts < t2)],
        "test": interactions[ts >= t2],
        "ranker_val_fit": interactions[ts < t0],
        "ranker_val_labels": interactions[(ts >= t0) & (ts < t1)],
        "ranker_test_fit": interactions[ts < t1],
        "ranker_test_labels": interactions[(ts >= t1) & (ts < t2)],
    }


def eval_windows(cutoffs: dict) -> dict:
    """Evaluation windows: name -> (C, lo, hi). Targets are positives with lo <= ts < hi."""
    t0, t1, t2 = cutoffs["T0"], cutoffs["T1"], cutoffs["T2"]
    return {
        "validation": (t1, t1, t2),
        "test": (t2, t2, float("inf")),
        "ranker_A": (t0, t0, t1),
        "ranker_B": (t1, t1, t2),
    }


# --------------------------------------------------------------------------- slices
def classify_items(inter: pd.DataFrame, items: pd.DataFrame, C: float, longtail_max: int = 5):
    """Return (slice per item_id, positive count before C per item_id)."""
    pos_before = (inter.loc[(inter["label"] == 1) & (inter["ts"] < C), "item_id"]
                  .value_counts())
    it = items.set_index("item_id")
    n = pos_before.reindex(it.index).fillna(0).astype(int)
    sl = pd.Series("warm", index=it.index, dtype=object)
    sl[n <= longtail_max] = "longtail"
    sl[n == 0] = "no_positive_history"
    sl[it["first_ts"] >= C] = "cold"          # global first review: decided from items only
    return sl, n


def item_slices(items: pd.DataFrame, interactions: pd.DataFrame, C: float,
                longtail_max: int = 5) -> pd.Series:
    """Map each item_id -> cold / longtail / warm / no_positive_history for cutoff C.

    `items` must have item_id and the GLOBAL first_ts. Works for any cutoff (the slices are
    relative to the retriever's training cutoff).
    """
    return classify_items(interactions, items, C, longtail_max)[0]


# --------------------------------------------------------------------------- targets
def eval_targets(inter: pd.DataFrame, items: pd.DataFrame, C: float, lo: float, hi: float,
                 longtail_max: int = 5):
    """Valid targets in [lo, hi) for cutoff C, with their slice, plus drop counts.

    Kept: positives on has_meta items, from users with >= 1 positive before C.
    """
    sl = item_slices(items, inter, C, longtail_max)
    has_meta = items.set_index("item_id")["has_meta"]
    tg = inter[(inter["label"] == 1) & (inter["ts"] >= lo) & (inter["ts"] < hi)]
    n_all = len(tg)
    tg = tg[tg["item_id"].map(has_meta).fillna(False).astype(bool)]
    dropped_meta = n_all - len(tg)
    users_before = tg["user_id"].nunique()
    prior = inter.loc[(inter["label"] == 1) & (inter["ts"] < C), "user_id"].unique()
    tg = tg[tg["user_id"].isin(prior)]
    stats = {"targets_dropped_no_meta": dropped_meta,
             "users_dropped_no_prior_positive": users_before - tg["user_id"].nunique()}
    tg = tg.assign(slice=tg["item_id"].map(sl))
    return tg, stats


# --------------------------------------------------------------------------- history / seen
def user_history(inter: pd.DataFrame, C: float) -> pd.DataFrame:
    """A user's input history: POSITIVES with ts < C. Never anything at or after C."""
    return inter[(inter["label"] == 1) & (inter["ts"] < C)]


def seen_items(inter: pd.DataFrame, C: float) -> pd.Series:
    """user_id -> set of items with ANY interaction before C (low ratings included).

    These are removed from the ranking at evaluation time.
    """
    return inter[inter["ts"] < C].groupby("user_id")["item_id"].agg(set)


# --------------------------------------------------------------------------- catalog
def eligible_catalog(items: pd.DataFrame, cutoffs: dict, which: str) -> pd.Index:
    """Item ids that may be recommended: has_meta and GLOBAL first_ts before the end.

    validation: first_ts < T2.  test: first_ts <= end of the data.
    ranker_A (window [T0,T1)): first_ts < T1.  ranker_B (window [T1,T2)): first_ts < T2.
    """
    if which in ("validation", "ranker_B"):
        ok = items["first_ts"] < cutoffs["T2"]
    elif which == "ranker_A":
        ok = items["first_ts"] < cutoffs["T1"]
    elif which == "test":
        ok = items["first_ts"] <= cutoffs["window_end"]
    else:
        raise ValueError("which must be 'validation', 'test', 'ranker_A' or 'ranker_B'")
    return pd.Index(items.loc[ok & items["has_meta"].astype(bool), "item_id"])
