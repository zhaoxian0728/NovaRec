"""Toy-data tests for novarec.data.weaker_likes."""
import numpy as np
import pandas as pd
import pytest

from novarec.data.weaker_likes import COLUMNS, weaker_likes

AS_OF = 100
WEIGHTS = {"unverified": 0.5, "three_star": 0.25}
ITEMS = pd.DataFrame({"item_id": ["a", "b", "c", "no_meta"], "has_meta": [True, True, True, False]})
LIKE = ("ann", "a", 10, 5.0, True)


def events(*rows):
    t = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "rating", "verified"])
    return t.assign(label=((t["rating"] >= 4) & t["verified"]).astype("int8"),
                    rating=t["rating"].astype("float32"))


@pytest.mark.parametrize("rating, verified, kind", [
    (5, False, "unverified"), (4, False, "unverified"),
    (3, False, "three_star"), (3, True, "three_star"), (3.5, True, "three_star"),
    (5, True, None), (4, True, None),                              # these are likes
    (1, True, None), (1, False, None), (2, True, None), (2, False, None), (2.9, False, None),
    (np.nan, True, None), (np.nan, False, None)])
def test_which_reviews_count(rating, verified, kind):
    inter = events(LIKE, ("ann", "b", 50, rating, verified))
    before = inter.copy()
    out = weaker_likes(inter, ITEMS, AS_OF, WEIGHTS)
    assert list(out.columns) == COLUMNS
    if kind is None:
        assert out.empty
    else:
        assert out.iloc[0].to_dict() == {"user_id": "ann", "item_id": "b", "ts": 50, "kind": kind,
                                         "weight": WEIGHTS[kind]}
        assert len(out) == 1
    pd.testing.assert_frame_equal(inter, before)                   # label never changes


def test_metadata_people_and_time():
    out = weaker_likes(events(
        LIKE,
        ("ann", "no_meta", 50, 3, True),                           # no metadata
        ("ann", "b", 99, 3, True), ("ann", "c", 100, 3, True),     # as_of itself is too late
        ("bob", "b", 50, 3, True),                                 # never liked anything
        ("cat", "b", 50, 5, False), ("cat", "a", 100, 5, True),    # the first like comes too late
        ("dan", "b", 5, 5, False), ("dan", "a", 99, 5, True),      # before the first like: fine
        ("eve", "b", 50, 3, True), ("eve", "no_meta", 60, 5, True)),  # a like on any product is enough
        ITEMS, AS_OF, WEIGHTS)
    assert list(zip(out["user_id"], out["item_id"], out["ts"])) == [
        ("ann", "b", 99), ("dan", "b", 5), ("eve", "b", 50)]


def test_later_events_change_nothing():
    early = [LIKE, ("ann", "b", 50, 3, True), ("bob", "b", 50, 5, False)]
    first = weaker_likes(events(*early), ITEMS, AS_OF, WEIGHTS)
    late = [("ann", "c", 100, 3, True), ("bob", "a", 100, 5, True), ("ann", "c", 500, 5, False)]
    pd.testing.assert_frame_equal(weaker_likes(events(*early, *late), ITEMS, AS_OF, WEIGHTS), first)
    assert len(first) == 1


def test_no_weaker_likes_gives_an_empty_table():
    out = weaker_likes(events(LIKE), ITEMS, AS_OF, WEIGHTS)
    assert out.empty and list(out.columns) == COLUMNS
