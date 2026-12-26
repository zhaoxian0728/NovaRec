"""XGBoost LambdaMART ranker over the top-100 candidates (CPU is fine).

Plain words
-----------
* group / qid = one user's candidate list. The ranker only learns which item should come FIRST
  inside a user's list, never compares items of different users.
* xgboost needs qid as an integer and the rows sorted by it, so users get codes 0, 1, 2, ...
  in sorted user_id order.
* hold-out = 10% of the training USERS, kept aside to decide when to stop adding trees
  (early stopping). A user is in exactly one part.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRanker

from novarec.eval.metrics import ndcg_at_k_batch
from novarec.ranking.features import FEATURE_COLS

HOLDOUT_FRAC = 0.10


def _sorted_by_user(table: pd.DataFrame) -> pd.DataFrame:
    """Rows sorted by user, then Two-Tower rank (stable), with qid = integer user code."""
    t = table.sort_values(["user_id", "rank"], kind="mergesort").reset_index(drop=True)
    t["qid"] = pd.factorize(t["user_id"], sort=True)[0]
    return t


def _ndcg_in_list(t: pd.DataFrame, score_col: str, k: int, ascending: bool) -> float:
    """Mean NDCG@k inside each user's candidate list (positives = y == 1)."""
    t = t.assign(_pos=np.arange(len(t)))
    t = t.sort_values(["qid", score_col, "rank"], ascending=[True, ascending, True],
                      kind="mergesort")
    lists, rel = [], []
    for _, g in t.groupby("qid", sort=True):
        order = g["_pos"].to_numpy()
        lists.append(order)
        rel.append(set(g.loc[g["y"] == 1, "_pos"].tolist()))
    width = max(len(x) for x in lists)
    recs = np.full((len(lists), width), -1, dtype=np.int64)
    for r, order in enumerate(lists):
        recs[r, :len(order)] = order
    return float(np.nanmean(ndcg_at_k_batch(recs, rel, k)))


def train_ranker(table: pd.DataFrame, cfg: dict, feature_cols=FEATURE_COLS):
    """Train XGBRanker(objective='rank:ndcg') on a table from build_ranker_table (with y).

    Users without a positive are dropped (they teach nothing). 10% of users (seeded) form the
    hold-out for early stopping. Returns (model, info dict).
    feature_cols: the columns the ranker may use, in order. Pass the same ones to the functions below.
    """
    has_pos = table.groupby("user_id")["y"].transform("max") > 0
    dropped = int(table.loc[~has_pos, "user_id"].nunique())
    t = _sorted_by_user(table[has_pos])
    users = np.sort(t["user_id"].unique())
    if len(users) < 2:
        raise ValueError(f"need at least 2 users with a positive to train, got {len(users)}")
    rng = np.random.default_rng(cfg["seed"])
    n_val = min(max(1, round(HOLDOUT_FRAC * len(users))), len(users) - 1)
    val_users = set(users[rng.permutation(len(users))[:n_val]].tolist())
    is_val = t["user_id"].isin(val_users).to_numpy()
    tr, va = t[~is_val], t[is_val]
    assert not set(tr["user_id"]) & set(va["user_id"]), "a user is in both parts"

    cols = list(feature_cols)
    model = XGBRanker(**cfg["ranker"]["params"], random_state=cfg["seed"])
    model.fit(tr[cols], tr["y"].to_numpy(), qid=tr["qid"].to_numpy(),
              eval_set=[(va[cols], va["y"].to_numpy())], eval_qid=[va["qid"].to_numpy()],
              verbose=False)
    k = cfg["eval"]["k_rank"]
    va = va.assign(_score=model.predict(va[cols]))
    info = {
        "best_iteration": int(getattr(model, "best_iteration", model.n_estimators - 1)),
        "users_dropped_no_positive": dropped,
        "train_users": int(tr["user_id"].nunique()), "train_rows": len(tr),
        "holdout_users": int(va["user_id"].nunique()), "holdout_rows": len(va),
        "train_user_ids": sorted(tr["user_id"].unique().tolist()),
        "holdout_user_ids": sorted(val_users),
        f"holdout_ndcg@{k}_two_tower": _ndcg_in_list(va, "rank", k, ascending=True),
        f"holdout_ndcg@{k}_ranker": _ndcg_in_list(va, "_score", k, ascending=False),
    }
    return model, info


def rerank_candidates(ranker, table: pd.DataFrame, feature_cols=FEATURE_COLS) -> pd.DataFrame:
    """Score every candidate and sort each user's list by score (high first).

    Ties keep the Two-Tower order (the lower `rank` wins). Returns user_id, item_id, tt_rank,
    ranker_score, ranker_rank (1 = best), sorted by user then ranker_rank. Same rows as `table`.
    """
    score = np.asarray(ranker.predict(table[list(feature_cols)]), dtype=np.float32)
    out = pd.DataFrame({"user_id": table["user_id"].to_numpy(),
                        "item_id": table["item_id"].to_numpy(),
                        "tt_rank": table["rank"].to_numpy().astype(np.int32),
                        "ranker_score": score})
    ucode = pd.factorize(out["user_id"], sort=True)[0]
    order = np.lexsort((out["tt_rank"].to_numpy(), -score.astype(np.float64), ucode))
    out = out.iloc[order].reset_index(drop=True)
    out["ranker_rank"] = (out.groupby("user_id", sort=False).cumcount() + 1).astype(np.int32)
    return out


def feature_importance(ranker, feature_cols=FEATURE_COLS) -> pd.DataFrame:
    """Per feature: total_gain (sum over all splits), its share, average gain, number of splits."""
    b = ranker.get_booster()
    total = b.get_score(importance_type="total_gain")
    avg = b.get_score(importance_type="gain")
    splits = b.get_score(importance_type="weight")
    df = pd.DataFrame({"feature": list(feature_cols)})
    df["total_gain"] = [float(total.get(f, 0.0)) for f in feature_cols]
    s = df["total_gain"].sum()
    df["share"] = df["total_gain"] / s if s > 0 else 0.0
    df["gain"] = [float(avg.get(f, 0.0)) for f in feature_cols]
    df["splits"] = [int(splits.get(f, 0)) for f in feature_cols]
    return df.sort_values("total_gain", ascending=False, kind="mergesort").reset_index(drop=True)
