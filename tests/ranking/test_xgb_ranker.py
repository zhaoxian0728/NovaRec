"""The optional feature_cols argument of xgb_ranker.py. Without it, nothing may change."""
import numpy as np
import pandas as pd
from xgboost import XGBRanker

from novarec.config import load_config
from novarec.ranking.features import FEATURE_COLS
from novarec.ranking.xgb_ranker import feature_importance, rerank_candidates, train_ranker

EXTRA = (*FEATURE_COLS, "helpful")


def toy_table(users=40, n=12, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame(rng.normal(size=(users * n, len(FEATURE_COLS))).astype(np.float32),
                     columns=list(FEATURE_COLS))
    t["rank"] = np.tile(np.arange(1, n + 1), users).astype(np.float32)
    t.insert(0, "user_id", np.repeat([f"u{j:02d}" for j in range(users)], n))
    t.insert(1, "item_id", [f"i{j}" for j in range(users * n)])
    t["y"] = (np.arange(users * n) % n == np.repeat(rng.integers(0, n, users), n)).astype(np.int8)
    return t.assign(helpful=(t["y"] + rng.normal(0, 0.1, len(t))).astype(np.float32))


def old_model(table, cfg, holdout):
    """What train_ranker did before it had feature_cols, written out here."""
    t = table.sort_values(["user_id", "rank"], kind="mergesort").reset_index(drop=True)
    qid = pd.factorize(t["user_id"], sort=True)[0]
    va = t["user_id"].isin(holdout).to_numpy()
    cols = list(FEATURE_COLS)
    model = XGBRanker(**cfg["ranker"]["params"], random_state=cfg["seed"])
    return model.fit(t.loc[~va, cols], t.loc[~va, "y"].to_numpy(), qid=qid[~va],
                     eval_set=[(t.loc[va, cols], t.loc[va, "y"].to_numpy())], eval_qid=[qid[va]],
                     verbose=False)


def test_without_feature_cols_nothing_changes():
    cfg, table = load_config(), toy_table()
    model, info = train_ranker(table, cfg)
    X = table[list(FEATURE_COLS)]
    want = old_model(table, cfg, info["holdout_user_ids"]).predict(X)
    assert np.array_equal(model.predict(X), want) and len(np.unique(want)) > 10
    assert model.get_booster().feature_names == list(FEATURE_COLS)      # `helpful` is not used

    ranked = rerank_candidates(model, table)
    score = pd.Series(want, index=table["item_id"])
    assert np.array_equal(ranked["ranker_score"], score.loc[ranked["item_id"]])
    order = table.assign(s=want).sort_values(["user_id", "s", "rank"], ascending=[True, False, True])
    assert ranked["item_id"].tolist() == order["item_id"].tolist()
    assert set(feature_importance(model)["feature"]) == set(FEATURE_COLS)

    named, _ = train_ranker(table, cfg, feature_cols=FEATURE_COLS)
    assert np.array_equal(named.predict(X), want)


def test_feature_cols_reach_all_three_functions():
    cfg, table = load_config(), toy_table()
    model, info = train_ranker(table, cfg, feature_cols=EXTRA)
    assert model.get_booster().feature_names == list(EXTRA)
    assert info["holdout_user_ids"] == train_ranker(table, cfg)[1]["holdout_user_ids"]
    ranked = rerank_candidates(model, table, feature_cols=EXTRA)
    first = set(ranked.loc[ranked["ranker_rank"] == 1, "item_id"])
    assert len(first & set(table.loc[table["y"] == 1, "item_id"])) >= 36         # of 40 people
    fi = feature_importance(model, feature_cols=EXTRA)
    assert fi["feature"].iloc[0] == "helpful" and len(fi) == 14


def test_the_version_1_features_stay():
    assert len(FEATURE_COLS) == 13 and FEATURE_COLS[-1] == "last_item_cos"
