"""CoOccurrence against a slow hand count, on random toy data."""
import math

import numpy as np
import pandas as pd
import pytest

from novarec.models.cooccurrence import COOC_COLS, CoOccurrence

CUT = {"window_start": 0, "T0": 60, "T1": 100, "T2": 150, "window_end": 200}
ITEMS = [f"i{j:02d}" for j in range(25)]
INDEX = {i: 24 - j for j, i in enumerate(ITEMS)}                   # not the order of the ids
CATALOG = pd.DataFrame({"item_id": ITEMS,                          # i00: too new, i01: no metadata
                        "first_ts": [180] + [5] * 24, "has_meta": [True, False] + [True] * 23})
USERS = [f"u{j:02d}" for j in range(20)]


def events(seed=0, n=400):
    """Few different times, so ties are common. i24 has no likes at all."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"user_id": rng.choice(USERS[:-1], n), "item_id": rng.choice(ITEMS[:-1], n),
                         "ts": rng.integers(1, 200, n) // 4 * 4, "label": rng.integers(0, 2, n)})


def fit(inter, max_likes=100, shrink=10, block=2000, window="T1"):
    return CoOccurrence(max_likes, shrink, block).fit(inter, CATALOG, cutoffs=CUT, window=window,
                                                      item_index=INDEX, seed=42)


def grid():
    """Every (person, product) pair, plus an unknown person and an unknown product."""
    return tuple(zip(*[(u, i) for i in [*ITEMS, "nope"] for u in [*USERS, "nobody"]]))


def hand_count(inter, as_of, max_likes, shrink):
    """{(person, product): (people, strength, last)}, with loops only."""
    likes = {}
    for r in inter.itertuples():
        if r.label == 1 and r.ts < as_of:
            mine = likes.setdefault(r.user_id, {})
            mine[r.item_id] = max(r.ts, mine.get(r.item_id, -1))
    newest = {u: sorted(m, key=lambda i: (m[i], i))[-max_likes:] for u, m in likes.items()}
    fans = {i: {u for u, m in newest.items() if i in m} for i in ITEMS}

    def c(a, b):
        return 0 if a == b else len(fans[a] & fans[b])

    def s(a, b):
        both = c(a, b)
        return both / (math.sqrt(len(fans[a]) * len(fans[b])) + shrink) if both else 0
    return {(u, i): (math.log1p(sum(c(h, i) for h in m)), sum(s(h, i) for h in m), s(m[-1], i))
            for u, m in newest.items() for i in ITEMS}


@pytest.mark.parametrize("block", [1, 3, 7, 2000])
@pytest.mark.parametrize("max_likes, shrink, window", [(100, 10, "T1"), (3, 2.5, "T1"), (4, 0, "T0")])
def test_clues_match_a_hand_count(block, max_likes, shrink, window):
    inter = events()
    people, products = grid()
    got = fit(inter, max_likes, shrink, block, window).features(people, products)
    truth = hand_count(inter, CUT[window], max_likes, shrink)
    want = np.array([truth.get(pair, (0, 0, 0)) for pair in zip(people, products)])
    assert tuple(got.columns) == COOC_COLS and (got.dtypes == np.float32).all()
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-5, atol=1e-6)
    assert (want > 0).any(axis=0).all() and (want == 0).any(axis=0).all()
    whole = fit(inter, max_likes, shrink, 2000, window).features(people, products)
    pd.testing.assert_frame_equal(got, whole, check_exact=True)    # blocks change nothing at all


def test_links_are_symmetric_sparse_and_without_a_diagonal():
    m = fit(events())
    for table in (m.C, m.S):
        assert (table != table.T).nnz == 0 and not table.diagonal().any()
        assert table.dtype == np.float32 and (table.data > 0).all()


@pytest.mark.parametrize("window", ["T0", "T1"])
def test_nothing_at_or_after_as_of_counts(window):
    inter, as_of = events(), CUT[window]
    people, products = grid()
    before = fit(inter, window=window).features(people, products)
    late = inter["ts"] >= as_of
    assert late.any() and (inter["ts"] == as_of).any()
    changed = inter.copy()
    changed.loc[late, "label"] = 1 - changed.loc[late, "label"]
    changed.loc[late, "item_id"] = "i05"
    extra = pd.DataFrame([(u, i, ts, 1) for u in USERS for i in ITEMS for ts in (as_of, as_of + 9)],
                         columns=inter.columns)
    for other in (changed, inter[~late], pd.concat([inter, extra])):
        after = fit(other, window=window).features(people, products)
        pd.testing.assert_frame_equal(before, after, check_exact=True)
    early = fit(pd.concat([inter, extra.assign(ts=as_of - 1)]), window=window)     # this one counts
    assert not before.equals(early.features(people, products))


def test_dislikes_change_nothing():
    inter = events()
    people, products = grid()
    before = fit(inter).features(people, products)
    dislikes = pd.DataFrame([(u, i, 99, 0) for u in USERS for i in ITEMS], columns=inter.columns)
    after = fit(pd.concat([inter, dislikes])).features(people, products)
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_a_product_without_likes_gets_zeros():
    inter = pd.concat([events(), pd.DataFrame([("u00", "i24", 100, 1), ("u01", "i24", 50, 0)],
                                              columns=["user_id", "item_id", "ts", "label"])])
    f = fit(inter).features(USERS, ["i24"] * len(USERS))
    assert len(f) == len(USERS) and not f.to_numpy().any()


def small(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])


def test_only_the_newest_likes_count():
    inter = small([("a", "i02", 1, 1), ("a", "i03", 2, 1), ("a", "i04", 3, 1), ("b", "i02", 1, 1),
                   ("b", "i05", 2, 1), ("c", "i04", 1, 1), ("c", "i06", 2, 1)])
    two, all_ = fit(inter, max_likes=2), fit(inter, max_likes=3)
    ask = (["a", "a"], ["i05", "i06"])                             # linked through i02 / i04
    assert (two.features(*ask)["cooc_people"] > 0).tolist() == [False, True]
    assert (all_.features(*ask)["cooc_people"] > 0).tolist() == [True, True]
    again = pd.concat([inter, small([("a", "i02", 4, 1)])])        # i02 liked again: now the newest
    assert (fit(again, max_likes=2).features(*ask)["cooc_people"] > 0).tolist() == [True, True]


def test_a_tie_for_the_newest_like_goes_to_the_largest_item_id():
    inter = small([("a", "i03", 5, 1), ("a", "i02", 5, 1), ("b", "i02", 1, 1), ("b", "i05", 2, 1),
                   ("c", "i03", 1, 1), ("c", "i06", 2, 1)])
    for rows in (inter, inter.iloc[::-1]):
        f = fit(rows).features(["a", "a"], ["i05", "i06"])
        assert (f["cooc_last"] > 0).tolist() == [False, True]      # the newest like is i03
        assert (f["cooc_strength"] > 0).all()


def test_no_likes_at_all():
    m = fit(events().assign(label=0))
    assert not m.features(["u00"], ["i02"]).to_numpy().any()
    assert (m.recommend(["u00"], 3, {}) == -1).all()


# ---------------------------------------------------------------------- recommend
@pytest.mark.parametrize("block", [1, 3, 2000])
def test_recommend_matches_the_hand_count(block):
    inter = events(n=250)
    seen = inter[inter["ts"] < CUT["T1"]].groupby("user_id")["item_id"].agg(set)
    model, users, k = fit(inter, block=block), [*USERS, "nobody"], 15
    recs = model.recommend(users, k, seen)
    truth = hand_count(inter, CUT["T1"], 100, 10)
    assert recs.shape == (len(users), k) and recs.dtype == np.int64
    padded = 0
    for u, row in zip(users, recs):
        got = row[row >= 0]
        assert (row[len(got):] == -1).all() and len(set(got)) == len(got)
        score = {INDEX[i]: truth[(u, i)][1] for i in ITEMS
                 if (u, i) in truth and i not in ("i00", "i01") and i not in seen.get(u, ())}
        good = {i for i, s in score.items() if s > 0}
        assert set(got) <= good and len(got) == min(k, len(good))
        mine = [score[i] for i in got]
        np.testing.assert_allclose(mine, sorted((score[i] for i in good), reverse=True)[:k])
        padded += len(got) < k
    assert padded > 0 and (recs[-1] == -1).all()
    assert np.array_equal(recs, fit(inter).recommend(users, k, seen))
    assert np.array_equal(recs[:, :5], model.recommend(users, 5, seen))


def test_equal_strengths_give_the_lower_index_first():
    inter = small([("a", "i02", 1, 1), *(("b", i, 1, 1) for i in ("i02", "i05", "i03", "i04"))])
    want = sorted(INDEX[i] for i in ("i03", "i04", "i05"))
    for rows in (inter, inter.iloc[::-1]):
        assert fit(rows).recommend(["a"], 4, {"a": {"i02"}})[0].tolist() == [*want, -1]


@pytest.mark.parametrize("bad", [{"max_likes_per_user": 0}, {"users_per_block": 0}, {"shrink": -1}])
def test_bad_settings(bad):
    with pytest.raises(ValueError, match="at least 1"):
        CoOccurrence(**bad)
