"""ranking/text_clues.py on toy data: a slow hand calculation, the old columns, and the as-of rule."""
import numpy as np
import pandas as pd
import pytest

from novarec.models.content_knn import ContentKNN
from novarec.ranking.features import build_ranker_table
from novarec.ranking.text_clues import EMBED_COLS, TextClues

CUT = {"window_start": 0, "T0": 100, "T1": 200, "T2": 300, "window_end": 400}
N_ITEMS, EMPTY = 25, 3                                             # product 3 has no text
INDEX = {f"i{j:02d}": j for j in range(N_ITEMS)}


def toy(seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(N_ITEMS, 7)).astype(np.float32)
    vectors[EMPTY] = 0
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.where(norm == 0, 1, norm)
    rows = [(f"u{u}", f"i{i:02d}", int(ts), int(label)) for u in range(12)
            for i, ts, label in zip(rng.choice(N_ITEMS, 9, replace=False), rng.integers(1, 400, 9),
                                    rng.random(9) < 0.8)]
    rows += [("tie", "i05", 50, 1), ("tie", "i09", 50, 1), ("tie", "i01", 50, 1),   # newest: i09
             ("tie", "i20", 10, 1), ("tie", "i21", 60, 0),                          # not a like
             ("empty", "i03", 40, 1),                              # the only like has no text
             ("late", "i04", 250, 1), ("hates", "i04", 5, 0),      # no like before T0
             ("no_meta", "zzz", 90, 1), ("no_meta", "i06", 20, 1)]
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])
    items = pd.DataFrame({"item_id": list(INDEX), "first_ts": 5, "has_meta": True})
    return inter.sample(frac=1, random_state=1, ignore_index=True), items, vectors


def pairs(inter):
    """Every person with every product, in a mixed order, plus an unknown person and product."""
    p = pd.MultiIndex.from_product([sorted(set(inter["user_id"])) + ["nobody"], [*INDEX, "zzz"]],
                                   names=["user_id", "item_id"]).to_frame(index=False)
    return p.sample(frac=1, random_state=2, ignore_index=True)


def clues(inter, items, vectors, window):
    return TextClues(vectors, inter, items, cutoffs=CUT, window=window, item_index=INDEX)


def by_hand(inter, vectors, as_of, user, item):
    likes = [(r.ts, r.item_id) for r in inter.itertuples()
             if r.user_id == user and r.label == 1 and r.ts < as_of]
    known = sorted({i for _, i in likes if i in INDEX})
    if item not in INDEX or not likes:
        return np.nan, np.nan
    v = vectors[INDEX[item]].astype(float)
    mean = sum((vectors[INDEX[i]].astype(float) for i in known), np.zeros(len(v)))
    size = np.sqrt((mean ** 2).sum())
    cos = float(v @ mean / size) if size > 0 else np.nan
    newest = max(likes)[1]                                         # a tie: the largest item_id
    both = newest in INDEX and vectors[INDEX[newest]].any() and v.any()
    return cos, float(v @ vectors[INDEX[newest]].astype(float)) if both else np.nan


@pytest.mark.parametrize("window", ["T0", "T1"])
def test_clues_equal_a_slow_hand_calculation(window):
    inter, items, vectors = toy()
    p = pairs(inter)
    got = clues(inter, items, vectors, window).features(p["user_id"], p["item_id"])
    want = [by_hand(inter, vectors, CUT[window], u, i) for u, i in p.itertuples(index=False)]
    assert list(got.columns) == list(EMBED_COLS) and (got.dtypes == np.float32).all()
    np.testing.assert_allclose(got.to_numpy(), np.array(want), atol=1e-6)
    t = pd.concat([p, got], axis=1).set_index(["user_id", "item_id"])
    assert t["embed_cos"].notna().sum() > 100 and t["embed_last_cos"].notna().sum() > 100
    assert t.loc[("tie", "i09"), "embed_last_cos"] == pytest.approx(1)
    assert t.loc[["empty", "hates", "nobody"]].isna().all(axis=None)
    assert t.loc[("tie", "i03"), "embed_cos"] == 0                 # no text: as in the old columns
    assert np.isnan(t.loc[("tie", "i03"), "embed_last_cos"])


@pytest.mark.parametrize("window", ["T0", "T1"])
def test_old_vectors_give_the_old_columns(window):
    inter, items, vectors = toy(3)
    p = pairs(inter)
    p = p[p["item_id"] != "zzz"].sort_values("user_id", kind="stable", ignore_index=True)
    users = list(p["user_id"].unique())
    recs = p["item_id"].map(INDEX).to_numpy().reshape(len(users), N_ITEMS)
    knn = ContentKNN().fit(inter, items, cutoffs=CUT, window=window, item_index=INDEX, content=vectors)
    content_cos = knn.score_items(users, recs).ravel()             # as in export_candidates
    old = build_ranker_table(p.assign(content_cos=content_cos), inter, items, CUT[window],
                             content=vectors, item_index=INDEX)
    got = clues(inter, items, vectors, window).features(p["user_id"], p["item_id"])
    assert np.array_equal(got["embed_cos"], old["content_cos"], equal_nan=True)
    assert np.array_equal(got["embed_last_cos"], old["last_item_cos"], equal_nan=True)


@pytest.mark.parametrize("window", ["T0", "T1"])
def test_events_at_or_after_the_cutoff_change_nothing(window):
    inter, items, vectors = toy()
    p, cut = pairs(inter), CUT[window]
    before = clues(inter, items, vectors, window).features(p["user_id"], p["item_id"])
    changed, late = inter.copy(), inter["ts"] >= cut
    changed.loc[late, ["item_id", "label"]] = ["i07", 1]
    more = pd.DataFrame({"user_id": sorted(set(inter["user_id"])), "item_id": "i08", "ts": cut,
                         "label": 1})                              # exactly at the cutoff
    changed = pd.concat([changed, more], ignore_index=True)
    after = clues(changed, items, vectors, window).features(p["user_id"], p["item_id"])
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    earlier = pd.concat([inter, more.assign(ts=cut - 1)], ignore_index=True)   # this one must count
    assert not before.equals(clues(earlier, items, vectors, window).features(p["user_id"],
                                                                             p["item_id"]))


def test_no_rows():
    inter, items, vectors = toy()
    got = clues(inter, items, vectors, "T0").features([], [])
    assert got.shape == (0, 2) and list(got.columns) == list(EMBED_COLS)
