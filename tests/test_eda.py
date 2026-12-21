"""Tests for novarec.data.eda on a tiny hand-made table (cutoff C = 100)."""
import json

import pandas as pd
import pytest

from novarec.data import eda

C = 100
LT = 5


def _rows():
    r = []  # (user, item, ts, label)
    # B: long-tail -> 2 positives before C
    r += [("p1", "B", 10, 1), ("p2", "B", 20, 1)]
    # W: warm -> exactly 6 positives before C (boundary: 5 would still be long-tail)
    r += [(f"w{i}", "W", 10 + i, 1) for i in range(6)]
    # L5: exactly 5 positives -> still long-tail
    r += [(f"l{i}", "L5", 10 + i, 1) for i in range(5)]
    # N: reviewed before C but only with a LOW rating (label 0) -> no_positive_history
    r += [("p1", "N", 30, 0)]
    # users' targets after C
    r += [("p1", "A", 150, 1),   # cold item
          ("p1", "W", 160, 1),  # warm target
          ("p2", "B2", 170, 1),  # long-tail: B2 has 1 positive before C (p3, below)
          ("p2", "N", 180, 1),  # no-positive-history target
          ("p2", "L5", 190, 1),  # long-tail target
          ("p1", "X", 150, 1),   # cold but NO metadata -> dropped
          ("low", "A", 155, 1),  # user whose only prior interaction is label 0
          ("new", "A", 156, 1),  # user with no prior interaction at all
          ]
    r += [("low", "B", 40, 0)]
    r += [("p3", "B2", 50, 1), ("p3", "B", 55, 1)]
    return r


@pytest.fixture
def data():
    inter = pd.DataFrame(_rows(), columns=["user_id", "item_id", "ts", "label"])
    first = inter.groupby("item_id")["ts"].min()
    items = pd.DataFrame({"item_id": first.index, "first_ts": first.values,
                          "first_ts_window": first.values, "title": "t"})
    items["has_meta"] = items["item_id"] != "X"
    # N was first reviewed long ago (global), A/X are brand new at 150
    return inter, items


def test_slices(data):
    inter, items = data
    sl, n = eda.classify_items(inter, items, C, LT)
    assert sl["A"] == "cold" and sl["X"] == "cold"
    assert sl["B"] == "longtail" and n["B"] == 3      # p1, p2, p3(55), low is label 0
    assert sl["L5"] == "longtail" and n["L5"] == 5
    assert sl["W"] == "warm" and n["W"] == 6
    assert sl["N"] == "no_positive_history" and n["N"] == 0


def test_cold_uses_global_first_ts_not_interactions(data):
    inter, items = data
    items = items.copy()
    # B's global first review is AFTER C even though (fake) windowed data shows older rows
    items.loc[items["item_id"] == "B", "first_ts"] = 120
    sl, _ = eda.classify_items(inter, items, C, LT)
    assert sl["B"] == "cold"
    # and an item with no windowed positives but an old global first_ts is NOT cold
    items.loc[items["item_id"] == "N", "first_ts"] = 1
    sl, _ = eda.classify_items(inter, items, C, LT)
    assert sl["N"] == "no_positive_history"


def test_targets_meta_and_prior_positive(data):
    inter, items = data
    tg, st = eda.window_targets(inter, items, C, C, float("inf"), LT)
    assert st["targets_dropped_no_meta"] == 1                    # X
    assert st["users_dropped_no_prior_positive"] == 2            # 'low' (label 0 only) and 'new'
    assert set(tg["user_id"]) == {"p1", "p2"}
    by = tg.groupby("slice")["user_id"].nunique().to_dict()
    assert by == {"cold": 1, "warm": 1, "longtail": 1, "no_positive_history": 1}


def test_four_windows():
    cut = {"T0": 10, "T1": 20, "T2": 30}
    w = eda.windows(cut)
    assert w["validation"] == (20, 20, 30)
    assert w["test"] == (30, 30, float("inf"))
    assert w["ranker_A"] == (10, 10, 20)
    assert w["ranker_B"] == (20, 20, 30)


def test_window_table_counts(data):
    inter, items = data
    cut = {"T0": 60, "T1": 100, "T2": 165}
    cfg = {"longtail_max_train_interactions": 5}
    t = eda.window_table(inter, items, cut, cfg)
    # test window: C=165, targets with ts>=165: p2 B2(170), p2 N(180), p2 L5(190)
    assert t.loc["test", "valid_targets"] == 3
    assert t.loc["test", "users_with_any_target"] == 1
    # validation: C=100, targets in [100,165)
    assert t.loc["validation", "users_cold"] == 1  # p1 -> A (low/new dropped, X no meta)


def test_cutoffs_from_calendar_span():
    day = 86400
    start = 1_600_000_000 // day * day            # midnight
    inter = pd.DataFrame({"ts": [start + 5 * 3600, start + 1000 * day]})
    cfg = {"test_frac_time": 0.1, "val_frac_time": 0.1, "ranker_frac_time": 0.1}
    c = eda.compute_cutoffs(inter, cfg)
    end = start + 1000 * day
    span = end - start
    assert c["window_start"] == start             # floored to the first day
    assert c["T2"] == pytest.approx(end - 0.1 * span)
    assert c["T1"] == pytest.approx(c["T2"] - 0.1 * span)
    assert c["T0"] == pytest.approx(c["T1"] - 0.1 * (c["T1"] - start))
    assert c["T0"] < c["T1"] < c["T2"]


def test_preview_never_cutoffs_json(tmp_path):
    with pytest.raises(ValueError):
        eda.save_cutoffs_preview({"T0": 1}, tmp_path / "cutoffs.json")
    p = eda.save_cutoffs_preview({"T0": 86400}, tmp_path / "cutoffs_preview.json")
    assert json.loads(p.read_text())["T0"] == 86400


def test_sweep_has_a_row_per_fraction(data):
    inter, items = data
    cfg = {"test_frac_time": 0.1, "val_frac_time": 0.1, "ranker_frac_time": 0.1,
           "longtail_max_train_interactions": 5}
    s = eda.cold_user_sweep(inter, items, cfg, fracs=(0.1, 0.5))
    assert list(s.index) == [0.1, 0.5]


def test_checks(data):
    inter, items = data
    assert eda.check_cold_have_no_history(inter, items, C)[1]
    assert eda.check_first_ts_order(items)[1]
    bad = items.copy()
    bad.loc[bad["item_id"] == "B", "first_ts"] = 120      # claims cold but has history
    assert not eda.check_cold_have_no_history(inter, bad, C)[1]
    bad2 = items.copy()
    bad2.loc[0, "first_ts_window"] = bad2.loc[0, "first_ts"] - 1
    assert not eda.check_first_ts_order(bad2)[1]
    sp = eda.spot_check_sample(inter, items, C, n=2, seed=1)
    assert set(sp["slice"]) == {"cold", "warm"}


def test_raw_timestamp_check(tmp_path, data):
    _, items = data
    f = tmp_path / "raw.jsonl"
    f.write_text(
        '{"parent_asin": "A", "timestamp": 150000}\n'
        '{"parent_asin": "A", "timestamp": 999000}\n'
        '{"parent_asin": "W", "timestamp": 999000}\nnot json\n')
    got = eda.earliest_raw_timestamps(f, ["A", "W"])
    assert got == {"A": 150, "W": 999}
    res = eda.compare_with_first_ts(got, items, ["A", "W"])
    assert list(res["result"]) == ["PASS", "FAIL"]       # W's first_ts is 10, raw says 999
    with pytest.raises(FileNotFoundError):
        eda.earliest_raw_timestamps(tmp_path / "nope.jsonl", ["A"])


def test_missing_full_outputs_message(tmp_path):
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample" / "interactions.parquet").write_text("x")
    with pytest.raises(FileNotFoundError, match="sample"):
        eda.load_full_outputs(tmp_path)
