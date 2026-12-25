"""Weaker likes: reviews that are not a like, but still say something good (version 2, step 4b).

Plain words
-----------
* like = label 1: a verified review with 4 or 5 stars. The models have only learned from these.
* unverified = 4 or 5 stars, but Amazon could not confirm the purchase (label 0).
* three_star = 3 stars, verified or not (label 0).
* weight = how much one of these reviews counts in training. A like counts 1.

They are only for training. `label` is never changed, so targets, item groups and seen products stay
exactly as they are.
"""
from __future__ import annotations

import pandas as pd

from .split import user_history

UNVERIFIED, THREE_STAR = "unverified", "three_star"
KINDS = (UNVERIFIED, THREE_STAR)
COLUMNS = ["user_id", "item_id", "ts", "kind", "weight"]


def weaker_likes(inter: pd.DataFrame, items: pd.DataFrame, as_of: float,
                 weights: dict) -> pd.DataFrame:
    """The weaker likes with ts < as_of, one row each, in the order of `inter`.

    Only products with metadata, and only people with at least one like (on any product) before as_of.
    1 and 2 star reviews and missing ratings are never used. weights: {kind: weight}, one per kind.
    """
    early = inter[(inter["ts"] < as_of) & (inter["label"] == 0)]
    has_meta = items.loc[items["has_meta"].astype(bool), "item_id"]
    people = user_history(inter, as_of)["user_id"].unique()
    early = early[early["item_id"].isin(has_meta) & early["user_id"].isin(people)]
    kind = pd.Series(None, index=early.index, dtype=object)
    kind[early["rating"] >= 4] = UNVERIFIED                        # a missing rating is never >= 4
    kind[(early["rating"] >= 3) & (early["rating"] < 4)] = THREE_STAR
    out = early.assign(kind=kind)[kind.notna()]
    out = out.assign(weight=out["kind"].map(weights).astype("float32"))
    return out[COLUMNS].reset_index(drop=True)
