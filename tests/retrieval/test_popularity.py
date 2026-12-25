"""Popularity baseline on toy data (no real files)."""
import json

import numpy as np
import pandas as pd

from novarec.models.popularity import Popularity, load_item_index

CUT = {"T0": 100, "T1": 200, "T2": 300, "window_end": 400}


def ev(u, i, ts, label=1):
    return {"user_id": u, "item_id": i, "ts": ts, "label": label}


def make(tmp_path):
    # a: 3 positives, b: 2, c: 1 (+ a low rating and a late positive that must not count),
    # cold1/cold2: first review at/after T1 (cold for T1), z: only in the test catalog.
    rows = [ev("u1", "a", 10), ev("u2", "a", 20), ev("u3", "a", 30),
            ev("u1", "b", 40), ev("u2", "b", 50),
            ev("u1", "c", 60), ev("u2", "c", 70, label=0), ev("u3", "c", 250),
            ev("u4", "d", 15, label=0)]
    inter = pd.DataFrame(rows)
    items = pd.DataFrame({
        "item_id": ["a", "b", "c", "d", "cold1", "cold2", "z"],
        "first_ts": [5, 5, 5, 5, 210, 220, 350],
        "has_meta": [True] * 7})
    index = {i: n for n, i in enumerate(sorted(items["item_id"]))}
    p = tmp_path / "item_index.json"
    p.write_text(json.dumps(index))
    return inter, items, load_item_index(p), index


def fit(tmp_path, window="T1", seed=42):
    inter, items, index, raw = make(tmp_path)
    return Popularity().fit(inter, items, cutoffs=CUT, window=window, item_index=index,
                            seed=seed), raw


def test_order_by_positive_count_and_cold_last(tmp_path):
    m, ix = fit(tmp_path)
    assert list(m.ranking[:3]) == [ix["a"], ix["b"], ix["c"]]
    assert set(m.ranking[3:]) == {ix["d"], ix["cold1"], ix["cold2"]}   # 0 positives
    assert ix["z"] not in m.ranking                                    # not eligible at T1


def test_only_positives_before_cutoff_count(tmp_path):
    m, ix = fit(tmp_path)
    score = dict(zip(m.ranking, m.scores, strict=True))
    assert score[ix["c"]] == 1          # low rating (70) and positive at ts 250 >= T1 ignored
    assert score[ix["d"]] == 0          # only a low rating


def test_seen_never_returned_and_low_rating_counts_as_seen(tmp_path):
    m, ix = fit(tmp_path)
    rec = m.recommend(["u1", "u4"], 5, {"u1": {"a", "c"}, "u4": {"d"}})
    assert not {ix["a"], ix["c"]} & set(rec[0])
    assert ix["d"] not in rec[1]
    assert rec[0][0] == ix["b"]


def test_same_seed_same_ranking(tmp_path):
    a, _ = fit(tmp_path, seed=1)
    b, _ = fit(tmp_path / ".", seed=1)
    assert (a.ranking == b.ranking).all()
    orders = {tuple(fit(tmp_path, seed=s)[0].ranking[3:]) for s in range(10)}
    assert len(orders) > 1              # the seed really does change tie order


def test_k_larger_than_catalog_and_everything_seen(tmp_path):
    m, ix = fit(tmp_path)
    rec = m.recommend(["u1", "u9"], 50, {"u1": set(ix)})
    assert rec.shape == (2, 50)
    assert (rec[0] == -1).all()                       # saw everything: empty, no error
    assert (rec[1] != -1).sum() == 6                  # whole T1 catalog, rest padded


def test_indices_match_item_index_file(tmp_path):
    m, ix = fit(tmp_path)
    file_ix = json.loads((tmp_path / "item_index.json").read_text())
    rec = m.recommend(["u9"], 3, {})
    assert [file_ix[i] for i in ("a", "b", "c")] == list(rec[0])
    assert file_ix == ix


def test_windows_use_matching_catalog(tmp_path):
    m0, ix = fit(tmp_path, "T0")
    assert set(m0.ranking) == {ix[i] for i in "abcd"}      # first_ts < T1 only
    m2, ix = fit(tmp_path, "T2")
    assert ix["z"] in m2.ranking and len(m2.ranking) == 7
    assert np.all(np.diff(m2.scores) <= 0)
