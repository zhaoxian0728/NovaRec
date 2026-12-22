"""ContentKNN on toy data (2-D vectors, no real files)."""
import numpy as np
import pandas as pd

from novarec.models.content_knn import ContentKNN

CUT = {"T0": 100, "T1": 200, "T2": 300, "window_end": 400}
IDS = ["a", "b", "c", "d", "cold", "z"]
# angles from item a: b is closest, then c, then d; cold sits right next to a too.
VEC = {"a": (1, 0), "b": (0.95, 0.31), "c": (0.7, 0.7), "d": (0, 1), "cold": (0.99, 0.14),
       "z": (1, 0)}
INDEX = {i: n for n, i in enumerate(IDS)}
CONTENT = np.array([VEC[i] for i in IDS], dtype=np.float32)


def ev(u, i, ts, label=1):
    return {"user_id": u, "item_id": i, "ts": ts, "label": label}


def make(extra=()):
    inter = pd.DataFrame([ev("u1", "a", 10), ev("u2", "d", 20), ev("u3", "a", 30, label=0),
                          ev("u1", "d", 250), *extra])
    items = pd.DataFrame({"item_id": IDS, "first_ts": [5, 5, 5, 5, 210, 350],
                          "has_meta": [True] * 6})      # z is outside the validation catalog
    model = ContentKNN().fit(inter, items, cutoffs=CUT, window="T1", item_index=INDEX,
                             content=CONTENT)
    seen = {u: set(g["item_id"]) for u, g in inter[inter["ts"] < 200].groupby("user_id")}
    return model, seen


def names(row):
    inv = {v: k for k, v in INDEX.items()}
    return [inv[i] if i >= 0 else None for i in row]


def test_single_item_history_gets_nearest_neighbours_first():
    model, seen = make()
    row = model.recommend(["u1"], 4, seen)[0]
    assert names(row) == ["cold", "b", "c", "d"]          # a is seen; d (ts 250) is not yet


def test_seen_items_never_returned_incl_low_rating():
    model, seen = make()
    rec = model.recommend(["u1", "u2", "u3"], 5, seen)
    assert "a" not in names(rec[0])
    assert "d" not in names(rec[1])
    assert "a" in seen["u3"] and "a" not in names(rec[2])


def test_cold_item_can_appear_and_outside_catalog_cannot():
    model, seen = make()
    row = names(model.recommend(["u2"], 5, seen)[0])
    assert "cold" in row and "z" not in row


def test_no_positive_history_or_unknown_user_is_padding():
    model, seen = make()
    rec = model.recommend(["u3", "nobody"], 3, seen)      # u3 only has a rating-0 event
    assert (rec == -1).all()


def test_chunked_equals_unchunked():
    model, seen = make([ev("u4", "b", 40), ev("u5", "c", 50), ev("u6", "cold", 60)])
    users = ["u1", "u2", "u3", "u4", "u5", "u6", "nobody"]
    full = model.recommend(users, 3, seen, chunk_size=100)
    for c in (1, 2, 3):
        assert np.array_equal(full, model.recommend(users, 3, seen, chunk_size=c))
