"""evaluate / compare on toy data with hand-computed answers."""
import numpy as np
import pandas as pd
import pytest

from novarec.config import load_config
from novarec.data import split
from novarec.eval.evaluate import compare, evaluate
from novarec.models.popularity import Popularity

CFG = load_config()
CFG["eval"] = dict(CFG["eval"], bootstrap_samples=100)

# items 0-9 warm, 10-19 longtail, 20-29 cold; 100+ are fillers that are nobody's target
SLICE = {**{i: "warm" for i in range(10)}, **{i: "longtail" for i in range(10, 20)},
         **{i: "cold" for i in range(20, 30)}}


def rows(heads, n_cols=100):
    """Rank lists that start with `heads` and continue with filler items 100, 101, ..."""
    out = np.arange(100, 100 + n_cols)[None, :].repeat(len(heads), axis=0)
    for r, h in enumerate(heads):
        out[r, :len(h)] = h
    return out


def test_hand_computed_per_slice(capsys):
    recs = rows([[0, 150, 20, 10], [150, 20], [150]])
    targets = [{0, 10, 20}, {20}, {1}]
    res = evaluate(recs, targets, SLICE, CFG)
    print(res.n_users)                                   # per-slice user counts
    t = res.table.set_index(["slice", "metric"])
    assert res.n_users == {"all": 3, "cold": 2, "longtail": 1, "warm": 2}
    d = lambda r: 1 / np.log2(r + 1)
    # user 0, all: hits at ranks 1, 3, 4 of 3 targets
    assert abs(res.per_user[("all", "NDCG@10")][0] - (d(1) + d(3) + d(4)) / (d(1) + d(2) + d(3))) < 1e-12
    assert t.loc[("cold", "Recall@100"), "mean"] == 1.0
    assert abs(t.loc[("cold", "NDCG@10"), "mean"] - (d(3) + d(2)) / 2) < 1e-12   # ranks 3 and 2
    assert abs(t.loc[("longtail", "NDCG@10"), "mean"] - d(4)) < 1e-12
    assert t.loc[("warm", "Recall@100"), "mean"] == 0.5   # user 0 finds it, user 2 misses (0, not NaN)
    assert t.loc[("warm", "NDCG@10"), "mean"] == 0.5


def test_cold_only_user_skipped_for_longtail_and_warm():
    res = evaluate(rows([[20]]), [{20}], SLICE, CFG)
    assert res.n_users == {"all": 1, "cold": 1, "longtail": 0, "warm": 0}
    assert np.isnan(res.per_user[("warm", "Recall@100")][0])
    assert np.isnan(res.per_user[("longtail", "NDCG@10")][0])


def test_fewer_than_100_columns_raises_and_padding_is_no_hit():
    with pytest.raises(ValueError, match="99 columns"):
        evaluate(rows([[0]], n_cols=99), [{0}], SLICE, CFG)
    recs = np.full((2, 100), -1)
    recs[1, 0] = 0                                       # second user: one real hit, rest padding
    res = evaluate(recs, [{0}, {0}], SLICE, CFG)
    assert list(res.per_user[("all", "Recall@100")]) == [0.0, 1.0]


@pytest.mark.parametrize("n_cold, flag", [(999, True), (1000, False), (1200, False)])
def test_unstable_flag_for_cold(n_cold, flag, capsys):
    recs = rows([[20]] * n_cold)
    res = evaluate(recs, [{20}] * n_cold, SLICE, CFG)
    cold = res.table[res.table["slice"] == "cold"]
    assert cold["unstable"].all() == flag and not res.table.loc[res.table["slice"] != "cold",
                                                                "unstable"].any()
    assert ("UNSTABLE" in capsys.readouterr().out) == flag


def test_compare_paired():
    n = 300
    targets = [{i % 10} for i in range(n)]
    good = rows([[i % 10] for i in range(n)])                    # always right
    half = rows([[i % 10] if i % 2 else [150] for i in range(n)])  # right half the time
    a, b = evaluate(good, targets, SLICE, CFG), evaluate(half, targets, SLICE, CFG)
    diff = compare(a, b).set_index(["slice", "metric"])
    assert diff.loc[("all", "Recall@100"), "ci_lo"] > 0
    same = compare(a, a).set_index(["slice", "metric"])
    r = same.loc[("all", "Recall@100")]
    assert r["ci_lo"] <= 0 <= r["ci_hi"]
    with pytest.raises(ValueError, match="number of users"):
        compare(a, evaluate(half[:10], targets[:10], SLICE, CFG))
    c = evaluate(half, targets, SLICE, CFG, user_ids=np.arange(n))
    d = evaluate(half, targets, SLICE, CFG, user_ids=np.arange(n)[::-1])
    with pytest.raises(ValueError, match="user_ids differ"):
        compare(c, d)


def test_popularity_cold_recall_is_zero():
    """Sanity guard: Popularity cannot find cold items. If this fails the slice logic is wrong."""
    cut = {"T0": 100, "T1": 200, "T2": 300, "window_end": 400}
    warm = [f"a{j}" for j in range(120)]
    cold = ["c0", "c1", "c2"]
    ev = []
    for u in range(20):                                   # each user saw 12 items; each item twice
        for r in range(12):
            ev.append({"user_id": f"u{u}", "item_id": warm[(12 * u + r) % 120], "ts": 10 + r,
                       "label": 1})
        ev.append({"user_id": f"u{u}", "item_id": "c0", "ts": 250, "label": 1})        # cold target
        ev.append({"user_id": f"u{u}", "item_id": warm[(12 * u + 60) % 120], "ts": 260,
                   "label": 1})                                                       # warm target
    inter = pd.DataFrame(ev)
    items = pd.DataFrame({"item_id": warm + cold, "first_ts": [5] * 120 + [250] * 3,
                          "has_meta": True})
    index = {i: n for n, i in enumerate(sorted(items["item_id"]))}
    C = cut["T1"]
    tg, _ = split.eval_targets(inter, items, C, C, cut["T2"])
    slices = split.item_slices(items, inter, C)
    pop = Popularity().fit(inter, items, cutoffs=cut, window="T1", item_index=index)
    users = sorted(tg["user_id"].unique())
    recs = pop.recommend(users, 100, split.seen_items(inter, C))
    sets = tg.groupby("user_id")["item_id"].agg(lambda s: {index[i] for i in s})
    res = evaluate(recs, [sets[u] for u in users], {index[i]: s for i, s in slices.items()}, CFG)
    print(res.n_users)
    assert res.n_users["cold"] == 20
    cold = res.table[(res.table["slice"] == "cold") & (res.table["metric"] == "Recall@100")]
    assert cold["mean"].iloc[0] == 0.0
