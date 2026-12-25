"""ETL tests on tiny hand-made JSONL files. Latest review in the data is 2023-01-01, so with a
3-year window the cutoff is 2020-01-01."""
import json

import pandas as pd
import pytest

from novarec.config import load_config
from novarec.data import etl

LEAKY = {"average_rating", "rating_number", "price", "images", "text", "review_text",
         "helpful_vote", "details", "store", "bought_together", "videos"}


def ms(day: str) -> int:
    return int(pd.Timestamp(day).timestamp() * 1000)


def rv(user, item, day, rating=5.0, ver=True):
    """One review row, with extra raw fields that must NOT reach the outputs."""
    return {"user_id": user, "parent_asin": item, "timestamp": ms(day), "rating": rating,
            "verified_purchase": ver, "text": "secret review text", "helpful_vote": 3,
            "title": "t", "asin": item, "images": []}


def three(user, items=("A", "B", "C"), day="2022-03-01"):
    """A user with 3 positive reviews: passes the user filter."""
    return [rv(user, it, day) for it in items]


LATEST = rv("late", "A", "2023-01-01")  # fixes the data's latest timestamp
LATE_USER = [LATEST, rv("late", "B", "2022-12-01"), rv("late", "C", "2022-12-02")]


def meta(item, **kw):
    r = {"parent_asin": item, "title": f"title {item}", "features": ["f1", "f2"],
         "description": ["d1", "d2"], "categories": ["Sports", "Camping"], "main_category": "Sports",
         "average_rating": 4.5, "rating_number": 99, "price": 9.9, "images": [{"x": 1}],
         "store": "s", "details": {}}
    r.update(kw)
    return r


def write(path, rows):
    with open(path, "w", encoding="utf8") as f:
        f.writelines((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows)


def run_etl(tmp_path, reviews, metas=None, n_buckets=3, **data):
    cfg = load_config()
    cfg["data"].update({"n_buckets": n_buckets, "chunk_rows": 4, "max_interactions": 10**9,
                        "min_user_positives": 3, "prefer_verified": True, **data})
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(exist_ok=True)
    write(raw / "Sports_and_Outdoors.jsonl", reviews)
    write(raw / "meta_Sports_and_Outdoors.jsonl",
          metas if metas is not None else [meta(i) for i in "ABCDEFGHIJKLMNOP"])
    res = etl.run(cfg, raw_dir=raw, out_dir=out, notes_path=None)
    read = lambda n: pd.read_parquet(out / n)
    return res, read("interactions.parquet"), read("items.parquet"), read("item_global_first_ts.parquet")


def test_ms_to_seconds_and_unit_detection(tmp_path):
    _, inter, _, _ = run_etl(tmp_path, LATE_USER + three("u"))
    assert inter[inter.user_id == "u"]["ts"].iloc[0] == int(pd.Timestamp("2022-03-01").timestamp())
    assert inter["ts"].max() == int(pd.Timestamp("2023-01-01").timestamp())
    p = tmp_path / "sec.jsonl"
    write(p, [{"timestamp": 1_600_000_000}, {"timestamp": 1_600_000_100}])
    assert etl.detect_timestamp_unit(p)[0] == "s"
    write(p, [{"timestamp": 1_600_000_000_000}])
    assert etl.detect_timestamp_unit(p)[0] == "ms"


def test_missing_ids_dropped_and_malformed_counted(tmp_path):
    bad = [
        "this is not json",
        {**rv("x", "A", "2022-03-01"), "user_id": None},
        {**rv("x", "A", "2022-03-01"), "parent_asin": None},
        {k: v for k, v in rv("x", "A", "2022-03-01").items() if k != "timestamp"},
    ]
    res, inter, _items, _glob = run_etl(tmp_path, LATE_USER + three("u") + bad)
    s = res["stats"]
    assert s["malformed_lines"] == 1 and s["missing_user_id"] == 1
    assert s["missing_item_id"] == 1 and s["missing_timestamp"] == 1
    assert "x" not in set(inter.user_id)


def test_duplicate_user_item_keeps_earliest_then_first_seen(tmp_path):
    rows = LATE_USER + three("u", ("B", "C", "D")) + [
        rv("u", "A", "2022-05-01", rating=1.0),   # later duplicate listed first in file...
        rv("u", "A", "2022-04-01", rating=5.0),   # ...earlier one must win
        rv("u", "E", "2022-06-01", rating=5.0),   # tie: first row seen wins
        rv("u", "E", "2022-06-01", rating=2.0),
    ]
    res, inter, _, _ = run_etl(tmp_path, rows)
    u = inter[inter.user_id == "u"].set_index("item_id")
    assert u.loc["A", "rating"] == 5.0 and u.loc["E", "rating"] == 5.0
    assert (inter.groupby(["user_id", "item_id"]).size() == 1).all()
    assert res["clean"]["rows_after_window"] - res["clean"]["rows_after_dedupe"] == 2


def test_label_threshold_is_4_and_negatives_stay(tmp_path):
    rows = LATE_USER + [rv("u", "B", "2022-03-01", 3.0), rv("u", "C", "2022-03-02", 4.0),
                        rv("u", "D", "2022-03-03", 5.0), rv("u", "E", "2022-03-04", 4.0),
                        rv("u", "F", "2022-03-05", 1.0)]
    _, inter, _, _ = run_etl(tmp_path, rows, prefer_verified=False)
    lab = inter[inter.user_id == "u"].set_index("item_id")["label"]
    assert lab.to_dict() == {"B": 0, "C": 1, "D": 1, "E": 1, "F": 0}  # label-0 rows are kept


def test_verified_rule(tmp_path):
    rows = LATE_USER + three("u") + [rv("u", "D", "2022-03-02", 5.0, ver=False)]
    res, inter, _, _ = run_etl(tmp_path, rows, prefer_verified=True)
    assert inter.set_index(["user_id", "item_id"]).loc[("u", "D"), "label"] == 0
    assert res["clean"]["positives_lost_to_verified_rule"] == 1
    assert res["clean"]["positives_rating_only"] == res["clean"]["positives_with_verified"] + 1
    (tmp_path / "b").mkdir()
    _, inter2, _, _ = run_etl(tmp_path / "b", rows, prefer_verified=False)
    assert inter2.set_index(["user_id", "item_id"]).loc[("u", "D"), "label"] == 1


def test_user_filter_at_three_positives(tmp_path):
    two_pos = [rv("two", "A", "2022-03-01"), rv("two", "B", "2022-03-01"),
               rv("two", "C", "2022-03-01", 2.0)]  # 2 positives + 1 negative
    _, inter, _, _ = run_etl(tmp_path, LATE_USER + three("three") + two_pos)
    assert set(inter.user_id) == {"late", "three"}


def test_user_level_subsampling_is_seeded_and_keeps_whole_users(tmp_path):
    rows = []
    for i in range(10):
        rows += three(f"u{i}") + [rv(f"u{i}", "D", "2022-03-02", 2.0)]  # 4 events per user
    rows += LATE_USER
    res, inter, _, _ = run_etl(tmp_path, rows, max_interactions=14)
    users = set(inter.user_id)
    assert len(inter) <= 14 and len(users) >= 2
    assert all(n in (3, 4) for n in inter.groupby("user_id").size())  # whole users only
    for u in users - {"late"}:
        assert (inter.user_id == u).sum() == 4
    (tmp_path / "again").mkdir()
    _, inter2, _, _ = run_etl(tmp_path / "again", rows, max_interactions=14, n_buckets=1)
    assert set(inter2.user_id) == users  # same seed -> same users, whatever the bucket count
    counts = pd.Series(1, index=[f"u{i}" for i in range(40)])
    a, b = (set(etl.subsample_users(counts, 10, s)) for s in (1, 2))
    assert len(a) == 10 and a != b
    assert res["clean"]["users_after_filter"] == 11


def test_no_leaky_columns_in_outputs(tmp_path):
    _, inter, items, glob = run_etl(tmp_path, LATE_USER + three("u"))
    assert list(inter.columns) == etl.INTERACTION_COLS
    assert list(items.columns) == etl.ITEM_COLS
    assert list(glob.columns) == ["item_id", "first_ts"]
    for df in (inter, items, glob):
        assert not LEAKY & set(df.columns)


def test_has_meta_false_keeps_interactions(tmp_path):
    res, inter, items, _ = run_etl(tmp_path, LATE_USER + three("u"),
                                   metas=[meta("A"), meta("B")])
    it = items.set_index("item_id")
    assert it.loc["A", "has_meta"] and not it.loc["C", "has_meta"]
    assert it.loc["C", "title"] == "" and list(it.loc["C", "categories"]) == []
    assert it.loc["A", "features"] == "f1 f2" and list(it.loc["A", "categories"]) == ["Sports", "Camping"]
    assert set(inter.item_id) == {"A", "B", "C"} and res["no_meta"] == 1


def test_window_measured_from_latest_timestamp(tmp_path):
    rows = LATE_USER + three("u") + [rv("u", "D", "2019-12-31"), rv("u", "E", "2020-01-02")]
    _, inter, _, _ = run_etl(tmp_path, rows)
    d = inter[inter.user_id == "u"]
    assert "E" in set(d.item_id) and "D" not in set(d.item_id)
    cutoff = etl.window_cutoff(int(pd.Timestamp("2023-01-01").timestamp()), 3)
    assert cutoff == int(pd.Timestamp("2020-01-01").timestamp())


def test_first_ts_is_global_and_first_ts_window(tmp_path):
    rows = (LATE_USER + three("u")
            # item Z: reviewed in 2015 by a user whose review is outside the window
            + [rv("old", "Z", "2015-06-01")]
            + [rv("u", "Z", "2022-06-01")]
            # item Y: its only reviewer has too few positives -> not in final data
            + [rv("lonely", "Y", "2022-02-01")]
            # item W: reviewed earlier in-window by a dropped user than by the kept user
            + [rv("lonely", "W", "2022-01-01"), rv("u", "W", "2022-06-02")])
    _, _inter, items, glob = run_etl(tmp_path, rows)
    g = glob.set_index("item_id")["first_ts"]
    sec = lambda d: int(pd.Timestamp(d).timestamp())
    it = items.set_index("item_id")
    assert g["Z"] == sec("2015-06-01") and it.loc["Z", "first_ts"] == sec("2015-06-01")
    assert it.loc["Z", "first_ts_window"] == sec("2022-06-01")
    assert "Y" in g.index and "Y" not in it.index and g["Y"] == sec("2022-02-01")
    assert it.loc["W", "first_ts"] == sec("2022-01-01")
    assert it.loc["W", "first_ts_window"] == sec("2022-06-02")
    assert set(glob.item_id) >= set(items.item_id)


def test_global_first_ts_survives_user_subsampling(tmp_path):
    rows = LATE_USER + three("u1") + three("u2") + three("u3") + [rv("u3", "P", "2021-05-05")]
    _res, inter, items, glob = run_etl(tmp_path, rows, max_interactions=4)
    assert len(set(inter.user_id)) == 1  # only one whole user fits
    assert "P" in set(glob.item_id)  # P is in the global file even if its user was sampled out
    assert set(glob.item_id) == {"A", "B", "C", "P"}
    assert items.first_ts.notna().all() and set(items.item_id) <= set(glob.item_id)


def test_sample_flag_needs_sample_files(tmp_path):
    cfg = load_config()
    with pytest.raises(FileNotFoundError):
        etl.run(cfg, raw_dir=tmp_path, out_dir=tmp_path / "o", notes_path=None)
