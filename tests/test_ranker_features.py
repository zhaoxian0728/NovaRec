"""Day 7: ranker features on toy data. Times are in days * DAY (unix seconds); as_of = day 100."""
import numpy as np
import pandas as pd
import pytest

from novarec.ranking.features import DAY, FEATURE_COLS, build_ranker_table

AS_OF = 100 * DAY
ROOT = "Sports & Outdoors"


def toy():
    items = pd.DataFrame({
        "item_id": ["a", "b", "c", "d", "cold", "nometa", "e"],
        "first_ts": [10 * DAY, 20 * DAY, 30 * DAY, 40 * DAY, 150 * DAY, 5 * DAY, 45 * DAY],
        "categories": [
            [ROOT, "Sports", "Golf", "Gloves"],
            [ROOT, "Sports", "Boxing", "Gloves"],      # same leaf NAME, other path
            [ROOT, "Sports", "Golf", "Gloves"],
            [ROOT, "Outdoor Recreation", "Camping"],
            ["Hunting & Fishing", "Shooting"],          # root missing
            [],
            [ROOT],                                     # root only -> no level 2
        ]})
    # cat ids (sorted level-2 names): Hunting & Fishing 0, Outdoor Recreation 1, Sports 2
    rows = [  # user, item, day, label
        ("u1", "a", 50, 1), ("u1", "b", 60, 1), ("u1", "c", 80, 1), ("u1", "d", 80, 1),
        ("u1", "nometa", 95, 0),                        # low rating: counts for "last event" only
        ("u2", "a", 75, 1), ("u2", "c", 69, 1), ("u2", "b", 71, 1),
        ("u3", "a", 99, 1),
        ("u2", "d", 100, 1),                            # exactly at as_of: ignored
        ("u3", "cold", 120, 1),                         # future
    ]
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "day", "label"])
    inter["ts"] = inter.pop("day") * DAY
    cands = pd.DataFrame({"user_id": ["u1", "u1", "u1", "u2", "u2"],
                          "item_id": ["cold", "c", "nometa", "d", "e"],
                          "rank": [1, 2, 3, 1, 2],
                          "tt_score": [0.9, 0.8, 0.7, 0.6, 0.5],
                          "content_cos": [0.1, 0.2, 0.3, 0.4, 0.5]})
    content = np.array([[1, 0], [0, 1], [0.6, 0.8], [0.8, 0.6], [0, 1], [0, 0]],
                       dtype=np.float32)
    item_index = {"a": 0, "b": 1, "c": 2, "d": 3, "cold": 4, "e": 5}   # e has empty text
    return cands, inter, items, content, item_index


def build(cands, inter, items, content, item_index, as_of=AS_OF, **kw):
    return build_ranker_table(cands, inter, items, as_of, content=content,
                              item_index=item_index, **kw)


def test_hand_computed_values():
    t = build(*toy()).set_index(["user_id", "item_id"])
    lp = np.log1p
    exp = {
        # positives before day 100: a 3 (2 in last 30 days), b 2 (1), c 2 (1), d 1 (1), cold 0
        ("u1", "c"): {"item_log_pos": lp(2), "item_pos_30d": 1, "item_age_days": 70,
                      "is_cold": 0, "cat_id": 2,
                      "cat_share": 2 / 4,         # a and c share Golf>Gloves; b does not
                      "last_item_cos": 0.96},     # last = d (tie at day 80, d > c)
        ("u1", "cold"): {"item_log_pos": 0, "item_pos_30d": 0, "item_age_days": np.nan,
                         "is_cold": 1, "cat_id": 0, "cat_share": 0, "last_item_cos": 0.6},
        ("u1", "nometa"): {"item_age_days": 95, "is_cold": 0, "cat_id": np.nan,
                           "cat_share": np.nan, "last_item_cos": np.nan},
        ("u2", "d"): {"item_log_pos": lp(1), "item_pos_30d": 1, "cat_id": 1, "cat_share": 0,
                      "last_item_cos": 0.8},      # u2's last positive = a (day 75)
        ("u2", "e"): {"cat_id": np.nan, "last_item_cos": np.nan},   # zero vector = unknown
    }
    for key, cols in exp.items():
        for col, v in cols.items():
            np.testing.assert_allclose(t.loc[key, col], v, rtol=1e-6, err_msg=f"{key} {col}")
    u1, u2 = t.loc[("u1", "c")], t.loc[("u2", "d")]
    assert u1["user_hist_len"] == 4 and u2["user_hist_len"] == 3
    np.testing.assert_allclose(u1["user_days_since_last"], 5)       # low-rated event at day 95
    np.testing.assert_allclose(u2["user_days_since_last"], 25)
    np.testing.assert_allclose(u1["user_mean_log_pop"], (lp(3) + 2 * lp(2) + lp(1)) / 4,
                               rtol=1e-6)
    np.testing.assert_allclose(t["tt_score"], [0.9, 0.8, 0.7, 0.6, 0.5], rtol=1e-6)


def test_future_changes_do_not_matter():
    cands, inter, items, content, idx = toy()
    base = build(cands, inter, items, content, idx)
    fut = inter["ts"] >= AS_OF
    changed = inter.copy()
    changed.loc[fut, "item_id"] = "a"                                   # change
    changed.loc[fut, "label"] = 0
    deleted = inter[~fut]                                               # delete
    added = pd.concat([inter, pd.DataFrame({                            # add (new user/item too)
        "user_id": ["u1", "u9", "u2"], "item_id": ["c", "new", "e"],
        "label": [1, 1, 1], "ts": [AS_OF, AS_OF + 5, 300 * DAY]})])
    moved = items.copy()
    moved.loc[moved["item_id"] == "cold", "first_ts"] = 300 * DAY       # cold stays cold
    for inter2, items2 in ((changed, items), (deleted, items), (added, items), (inter, moved)):
        pd.testing.assert_frame_equal(base, build(cands, inter2, items2, content, idx))


def test_event_at_cutoff_ignored_just_before_used():
    cands, inter, items, content, idx = toy()
    at = build(cands, inter, items, content, idx)
    before = inter.copy()
    before.loc[(before.user_id == "u2") & (before.item_id == "d"), "ts"] = AS_OF - 1
    b = build(cands, before, items, content, idx)
    row = (at.user_id == "u2") & (at.item_id == "d")
    assert at.loc[row, "item_log_pos"].item() == pytest.approx(np.log1p(1))
    assert b.loc[row, "item_log_pos"].item() == pytest.approx(np.log1p(2))
    assert b.loc[row, "user_hist_len"].item() == 4


def test_category_ids_same_for_every_cutoff():
    cands, inter, items, content, idx = toy()
    t1 = build(cands, inter, items, content, idx, as_of=AS_OF)
    t2 = build(cands, inter, items, content, idx, as_of=200 * DAY)
    np.testing.assert_array_equal(t1["cat_id"], t2["cat_id"])
    np.testing.assert_array_equal(t1["cat_id"], [0, 2, np.nan, 1, np.nan])


def test_rows_order_dtypes_and_labels():
    cands, inter, items, content, idx = toy()
    shuffled = cands.sample(frac=1, random_state=0).reset_index(drop=True)
    labels = pd.DataFrame({"user_id": ["u1", "u2", "u3", "u1"], "item_id": ["c", "e", "a", "d"],
                           "label": [1, 1, 1, 0]})                     # label 0 row is not a positive
    t = build(shuffled, inter, items, content, idx, labels=labels)
    assert len(t) == len(shuffled)
    assert t.index.equals(pd.RangeIndex(len(shuffled)))
    assert t[["user_id", "item_id"]].equals(shuffled[["user_id", "item_id"]])
    assert list(t.columns) == ["user_id", "item_id", *FEATURE_COLS, "y"]
    assert "y" not in FEATURE_COLS
    assert (t[list(FEATURE_COLS)].dtypes == np.float32).all()
    want = {("u1", "c"), ("u2", "e")}
    assert t["y"].tolist() == [int((u, i) in want) for u, i in zip(t.user_id, t.item_id)]
    ref = build(cands, inter, items, content, idx).set_index(["user_id", "item_id"])
    pd.testing.assert_frame_equal(t.drop(columns="y").set_index(["user_id", "item_id"]),
                                  ref.loc[list(zip(t.user_id, t.item_id))])


def test_missing_inputs_give_nan():
    cands, inter, items, _, _ = toy()
    t = build_ranker_table(cands.drop(columns="content_cos"), inter, items[["item_id"]], AS_OF)
    for col in ("content_cos", "item_age_days", "is_cold", "cat_id", "cat_share",
                "last_item_cos"):
        assert t[col].isna().all(), col
    assert t["user_hist_len"].notna().all()
