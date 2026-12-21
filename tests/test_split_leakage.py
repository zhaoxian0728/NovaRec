"""Day 2: the split must never let the future leak into the past. Toy data only."""
import pandas as pd
import pytest

from novarec.config import load_config
from novarec.data import split

DAY = 86400
START = 1_600_000_000 // DAY * DAY            # a midnight UTC
CFG = {"test_frac_time": 0.15, "val_frac_time": 0.10, "ranker_frac_time": 0.10}


def ev(user, item, ts, label=1):
    return {"user_id": user, "item_id": item, "ts": ts, "label": label}


@pytest.fixture
def toy():
    """100-day window. Every item is reviewed at its first_ts or later."""
    rows = [ev("u0", "i0", START + 1)]                        # fixes window start (day 0)
    rows += [ev(f"u{k}", f"i{k % 7}", START + k * DAY // 2) for k in range(1, 199)]
    rows += [ev("u0", "i1", START + 100 * DAY)]               # window end
    inter = pd.DataFrame(rows)
    items = pd.DataFrame({"item_id": [f"i{k}" for k in range(7)],
                          "first_ts": START, "has_meta": True})
    return inter, items


def test_cutoffs_ordered_and_calendar(toy):
    inter, _ = toy
    c = split.compute_cutoffs(inter, CFG)
    assert c["T0"] < c["T1"] < c["T2"]
    span = 100 * DAY
    t2 = START + span - 0.15 * span
    t1 = t2 - 0.10 * span
    assert c["window_start"] == START and c["window_end"] == START + span
    assert c["T2"] == pytest.approx(t2) and c["T1"] == pytest.approx(t1)
    assert c["T0"] == pytest.approx(t1 - 0.10 * (t1 - START))


def test_cutoffs_accept_full_config(toy):
    inter, _ = toy
    c = split.compute_cutoffs(inter, load_config())
    assert c["T0"] < c["T1"] < c["T2"]


def test_windows_respect_cutoffs(toy):
    inter, _ = toy
    c = split.compute_cutoffs(inter, CFG)
    w = split.make_windows(inter, c)
    assert (w["train"]["ts"] < c["T1"]).all()
    assert w["val"]["ts"].between(c["T1"], c["T2"], inclusive="left").all()
    assert (w["test"]["ts"] >= c["T2"]).all()
    assert (w["ranker_val_fit"]["ts"] < c["T0"]).all()
    assert w["ranker_val_labels"]["ts"].between(c["T0"], c["T1"], inclusive="left").all()
    assert (w["ranker_test_fit"]["ts"] < c["T1"]).all()
    assert w["ranker_test_labels"]["ts"].between(c["T1"], c["T2"], inclusive="left").all()
    # train / val / test cover every event exactly once
    assert len(w["train"]) + len(w["val"]) + len(w["test"]) == len(inter)
    assert all(len(w[k]) > 0 for k in w)


def test_cold_items_have_no_events_before_cutoff():
    C = START + 50 * DAY
    inter = pd.DataFrame([ev("a", "old", START), ev("a", "new", C + 5)])
    items = pd.DataFrame({"item_id": ["old", "new"], "first_ts": [START, C + 5],
                          "has_meta": True})
    sl = split.item_slices(items, inter, C)
    assert sl["new"] == "cold"
    cold = sl.index[sl == "cold"]
    assert not ((inter["item_id"].isin(cold)) & (inter["ts"] < C)).any()


def test_cold_uses_global_first_ts_not_windowed_data():
    # "x" has NO interactions before C in the table, but was first reviewed long ago.
    C = START + 50 * DAY
    inter = pd.DataFrame([ev("a", "x", C + 1)])
    items = pd.DataFrame({"item_id": ["x"], "first_ts": [START], "has_meta": True})
    assert split.item_slices(items, inter, C)["x"] == "no_positive_history"


def test_slice_thresholds_5_longtail_6_warm():
    C = 1000
    rows = [ev(f"u{k}", "five", k) for k in range(5)] + [ev(f"u{k}", "six", k) for k in range(6)]
    inter = pd.DataFrame(rows)
    items = pd.DataFrame({"item_id": ["five", "six"], "first_ts": 0, "has_meta": True})
    sl = split.item_slices(items, inter, C)
    assert sl["five"] == "longtail" and sl["six"] == "warm"


def test_no_positive_history_bucket():
    C = 1000
    inter = pd.DataFrame([ev("a", "bad", 10, label=0), ev("a", "ok", 10)])
    items = pd.DataFrame({"item_id": ["bad", "ok", "none"], "first_ts": [10, 10, 20],
                          "has_meta": True})
    sl = split.item_slices(items, inter, C)
    assert sl["bad"] == "no_positive_history"      # only a 2-star before C
    assert sl["none"] == "no_positive_history"     # reviewed before C, nothing in the table
    assert sl["ok"] == "longtail"


def test_slices_work_for_any_cutoff():
    inter = pd.DataFrame([ev("a", "i", 10), ev("b", "i", 20), ev("c", "i", 30)])
    items = pd.DataFrame({"item_id": ["i"], "first_ts": [10], "has_meta": True})
    assert split.item_slices(items, inter, 5)["i"] == "cold"
    assert split.item_slices(items, inter, 25)["i"] == "longtail"


def test_low_rating_is_seen_but_not_history():
    C = 100
    inter = pd.DataFrame([ev("a", "bad", 10, label=0), ev("a", "good", 20)])
    hist = split.user_history(inter, C)
    assert list(hist["item_id"]) == ["good"]
    assert split.seen_items(inter, C)["a"] == {"bad", "good"}


def test_history_never_includes_future():
    C = 100
    inter = pd.DataFrame([ev("a", "x", 99), ev("a", "y", 100), ev("a", "z", 101)])
    assert list(split.user_history(inter, C)["item_id"]) == ["x"]
    assert split.seen_items(inter, C)["a"] == {"x"}


def test_targets_need_meta_and_prior_positive():
    C = 100
    inter = pd.DataFrame([
        ev("a", "p", 10), ev("a", "t_ok", 150), ev("a", "t_nometa", 151),
        ev("b", "t_ok", 160),                     # b has no positive before C
        ev("c", "p", 10, label=0), ev("c", "t_ok", 170),   # c only has a low rating before C
    ])
    items = pd.DataFrame({"item_id": ["p", "t_ok", "t_nometa"], "first_ts": [10, 10, 10],
                          "has_meta": [True, True, False]})
    tg, _ = split.eval_targets(inter, items, C, C, 200)
    assert list(tg["user_id"]) == ["a"] and list(tg["item_id"]) == ["t_ok"]


def test_eligible_catalog_uses_global_first_ts_and_meta():
    c = {"T2": 100, "window_end": 200}
    items = pd.DataFrame({"item_id": ["early", "mid", "late", "nometa"],
                          "first_ts": [10, 150, 250, 10],
                          "has_meta": [True, True, True, False]})
    assert list(split.eligible_catalog(items, c, "validation")) == ["early"]
    assert list(split.eligible_catalog(items, c, "test")) == ["early", "mid"]


def test_save_cutoffs(tmp_path, toy):
    import json
    inter, _ = toy
    c = split.compute_cutoffs(inter, CFG)
    p = split.save_cutoffs(c, CFG, tmp_path / "cutoffs.json")
    d = json.loads(p.read_text())
    assert d["T0"] == c["T0"] and d["fractions"]["test_frac_time"] == 0.15
