"""Day 7b: xgb_ranker + scripts/run_ranker.py on toy data (CPU, candidates written directly)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from novarec.config import load_config
from novarec.ranking.features import FEATURE_COLS, build_ranker_table
from novarec.ranking.xgb_ranker import rerank_candidates, train_ranker

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("run_ranker", scripts / "run_ranker.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

CUT = {"window_start": 0, "T0": 100, "T1": 200, "T2": 300, "window_end": 400}
FINAL = {"final": {"fixed_epochs": 2, "t1_checkpoint": "tuning/run/two_tower_T1.pt"},
         "ranker": {"params": {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 20,
                               "subsample": 0.8, "colsample_bytree": 0.8}}}
N_ITEMS, N_USERS = 30, 40


def toy_events(seed=0):
    """Every user: 3 likes before T0, then 2 events in [T0, T1) and 2 in [T1, T2)."""
    rng = np.random.default_rng(seed)
    first = {f"i{j:02d}": (5 if j < 18 else 150 if j < 23 else 250 if j < 27 else 350)
             for j in range(N_ITEMS)}
    rows = []
    for u in range(N_USERS):
        old = rng.choice(18, size=3, replace=False)
        rows += [(f"u{u:02d}", f"i{j:02d}", int(rng.integers(1, 100)), 1) for j in old]
        rest = [j for j in rng.permutation(N_ITEMS) if j not in old]
        a = [j for j in rest if first[f"i{j:02d}"] < 200][:2]
        b = [j for j in rest if first[f"i{j:02d}"] < 300 and j not in a][:2]
        for j in a:
            rows.append((f"u{u:02d}", f"i{j:02d}", int(rng.integers(max(first[f"i{j:02d}"], 100),
                                                                    200)), int(rng.random() < 0.7)))
        for j in b:
            rows.append((f"u{u:02d}", f"i{j:02d}", int(rng.integers(max(first[f"i{j:02d}"], 200),
                                                                    300)), int(rng.random() < 0.7)))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])
    cats = [[] if j in (3, 20) else ["Sports & Outdoors", f"C{j % 3}", f"L{j % 5}"]
            for j in range(N_ITEMS)]
    items = pd.DataFrame({"item_id": list(first), "first_ts": list(first.values()),
                          "has_meta": True, "categories": cats})
    return inter, items


def toy_candidates(inter, items, C, end, seed):
    """All unseen items with first_ts < end, ranked by a random Two-Tower score, for the users
    with a positive in [C, end) (like Day 6b: only the window's evaluation users)."""
    rng = np.random.default_rng(seed)
    ok = items.loc[items["first_ts"] < end, "item_id"].tolist()
    seen = inter[inter["ts"] < C].groupby("user_id")["item_id"].agg(set)
    win = inter[(inter["ts"] >= C) & (inter["ts"] < end) & (inter["label"] == 1)]
    rows = []
    for u in sorted(set(seen.index) & set(win["user_id"])):
        its = [i for i in ok if i not in seen[u]]
        sc = np.sort(rng.random(len(its)))[::-1]
        for r, (i, s) in enumerate(zip(rng.permutation(its), sc)):
            rows.append((u, i, r + 1, np.float32(s), np.float32(rng.uniform(-1, 1))))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rank", "tt_score", "content_cos"])


def setup(tmp_path, inter=None):
    ev, items = toy_events()
    inter = ev if inter is None else inter
    interim, art = tmp_path / "interim", tmp_path / "artifacts"
    interim.mkdir(parents=True)
    (art / "features").mkdir(parents=True)
    inter.to_parquet(interim / "interactions.parquet")
    items.to_parquet(interim / "items.parquet")
    index = {i: n for n, i in enumerate(sorted(items["item_id"]))}
    (art / "cutoffs.json").write_text(json.dumps(CUT))
    (art / "features" / "item_index.json").write_text(json.dumps(index))
    for k, w in enumerate(("T0", "T1")):
        d = art / "features" / w
        d.mkdir()
        v = np.random.default_rng(10 + k).normal(size=(len(index), 6)).astype("float32")
        np.save(d / "content.npy", v / np.linalg.norm(v, axis=1, keepdims=True))
        np.savez(d / "categories.npz", leaf=np.arange(len(index)) % 4, top=np.ones(len(index)))
    toy_candidates(ev, items, 100, 200, 1).to_parquet(art / "candidates_T0.parquet")
    toy_candidates(ev, items, 200, 300, 2).to_parquet(art / "candidates_T1.parquet")
    final = tmp_path / "final.yaml"
    final.write_text(yaml.safe_dump(FINAL))
    cfg = load_config()
    cfg["eval"] = dict(cfg["eval"], bootstrap_samples=50)
    return cfg, interim, art, final


def go(tmp_path, cfg, interim, art, final, **kw):
    kw.setdefault("tuning_csv", None)
    kw.setdefault("expect_t0", None)
    return rr.run(str(interim), str(art), dict(cfg), final_path=final,
                  reports=str(tmp_path / "reports"), **kw)


def random_table(n_users=20, n_items=10, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({"user_id": np.repeat([f"u{i:02d}" for i in range(n_users)], n_items),
                      "item_id": np.tile([f"i{j}" for j in range(n_items)], n_users)})
    for c in FEATURE_COLS:
        t[c] = rng.random(len(t)).astype(np.float32)
    t["rank"] = np.tile(np.arange(1, n_items + 1), n_users).astype(np.float32)
    t["y"] = (rng.random(len(t)) < 0.2).astype(np.int8)
    return t


# ---------------------------------------------------------------------- tests
def test_full_flow_writes_every_output(tmp_path, capsys):
    cfg, interim, art, final = setup(tmp_path)
    out = go(tmp_path, cfg, interim, art, final)
    text = capsys.readouterr().out
    rep = tmp_path / "reports"
    for p in (rep / "val_ranker.csv", rep / "ranker_importance.csv",
              rep / "figures" / "ranker_importance.png", art / "ranker_val.json",
              art / "ranker_val_features.json", art / "ranked_T1.parquet"):
        assert p.exists() and p.stat().st_size > 0, p
    ranked = pd.read_parquet(art / "ranked_T1.parquet")
    assert list(ranked.columns) == ["user_id", "item_id", "tt_rank", "ranker_score", "ranker_rank"]
    meta = json.loads((art / "ranker_val_features.json").read_text())
    assert meta["feature_names"] == list(FEATURE_COLS)
    val = pd.read_csv(rep / "val_ranker.csv")
    assert set(val["model"]) == {rr.STAGE_A, rr.STAGE_B}
    assert {"NDCG@10_diff", "diversity", "coverage"} <= set(val.columns)
    imp = pd.read_csv(rep / "ranker_importance.csv")
    assert set(imp["feature"]) == set(FEATURE_COLS) and abs(imp["share"].sum() - 1) < 1e-6
    for s in ("Category check: root 'Sports & Outdoors'", "Feature check, T0", "Feature check, T1",
              "Best iteration", "Criterion 4", "PASS"):
        assert s in text
    printed = text.replace(str(tmp_path), "")                   # pytest's folder says "test"
    assert "T2" not in printed and "test" not in printed.lower(), \
        [ln for ln in printed.splitlines() if "T2" in ln or "test" in ln.lower()]
    assert not any("T2" in p.name or "test" in p.name for p in art.rglob("*"))
    assert out["criterion_4"].keys() == {"overall_up", "cold_drop", "holds"}


def test_holdout_users_disjoint_and_no_positive_users_dropped():
    t = random_table()
    t.loc[t["user_id"] == "u05", "y"] = 0                       # u05 has no positive
    cfg = load_config()
    cfg["ranker"] = dict(cfg["ranker"], params=dict(FINAL["ranker"]["params"],
                                                    objective="rank:ndcg", eval_metric="ndcg@10",
                                                    early_stopping_rounds=5))
    _, info = train_ranker(t, cfg)
    tr, ho = set(info["train_user_ids"]), set(info["holdout_user_ids"])
    assert not tr & ho and len(ho) == 2
    with_pos = set(t.loc[t["y"] == 1, "user_id"])
    assert tr | ho == with_pos and "u05" not in tr | ho
    assert info["users_dropped_no_positive"] == 1


class _Const:
    def predict(self, X):
        return np.zeros(len(X), dtype=np.float32)


def test_rerank_keeps_items_and_ties_keep_two_tower_order():
    t = random_table().sample(frac=1, random_state=0)            # rows shuffled
    ranked = rerank_candidates(_Const(), t)
    for u, g in ranked.groupby("user_id"):
        assert list(g["tt_rank"]) == sorted(g["tt_rank"])            # all ties -> TT order
        assert list(g["ranker_rank"]) == list(range(1, len(g) + 1))
        assert set(g["item_id"]) == set(t.loc[t["user_id"] == u, "item_id"])
    assert len(ranked) == len(t)


def test_rerank_sorts_by_score_then_tt_rank():
    t = random_table(n_users=1, n_items=4)

    class M:
        def predict(self, X):
            return np.array([0.1, 0.5, 0.5, 0.9], dtype=np.float32)
    r = rerank_candidates(M(), t)
    assert list(r["tt_rank"]) == [4, 2, 3, 1]


def test_tables_use_only_events_before_their_cutoff(tmp_path):
    cfg, _, art, _ = setup(tmp_path)
    inter, items = toy_events()
    index = json.loads((art / "features" / "item_index.json").read_text())
    content = {w: np.load(art / "features" / w / "content.npy") for w in ("T0", "T1")}
    c0 = pd.read_parquet(art / "candidates_T0.parquet")
    c1 = pd.read_parquet(art / "candidates_T1.parquet")

    # T0: change events at/after T0 that leave the [T0, T1) positives alone.
    t0 = inter.copy()
    neg = (t0["ts"] >= 100) & (t0["label"] == 0)
    t0.loc[neg, "item_id"] = "i00"
    t0.loc[t0["ts"] >= 200, "label"] = 1 - t0.loc[t0["ts"] >= 200, "label"]
    t0 = pd.concat([t0, pd.DataFrame({"user_id": ["u00", "u01"], "item_id": ["i01", "i02"],
                                      "ts": [100, 150], "label": [0, 0]})])
    a = rr.training_table(inter, items, c0, CUT, index, content["T0"], cfg, None)
    b = rr.training_table(t0, items, c0, CUT, index, content["T0"], cfg, None)
    pd.testing.assert_frame_equal(a, b)

    # T1: change anything at/after T1.
    t1 = inter.copy()
    late = t1["ts"] >= 200
    t1.loc[late, "label"] = 1 - t1.loc[late, "label"]
    t1.loc[late, "item_id"] = "i05"
    t1 = pd.concat([t1, pd.DataFrame({"user_id": ["u00"], "item_id": ["i09"], "ts": [200],
                                      "label": [1]})])
    pd.testing.assert_frame_equal(
        rr.validation_table(inter, items, c1, CUT, index, content["T1"]),
        rr.validation_table(t1, items, c1, CUT, index, content["T1"]))


def test_same_seed_same_ranking(tmp_path):
    a = go(tmp_path / "a", *setup(tmp_path / "a"))
    b = go(tmp_path / "b", *setup(tmp_path / "b"))
    pd.testing.assert_frame_equal(a["ranked"], b["ranked"])


@pytest.mark.parametrize("w", ["T0", "T1"])
def test_missing_candidates_fail_clearly(tmp_path, w):
    cfg, interim, art, final = setup(tmp_path)
    (art / f"candidates_{w}.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=f"candidates_{w}.parquet not found"):
        go(tmp_path, cfg, interim, art, final)
    assert not (tmp_path / "reports").exists() and not (art / "ranker_val.json").exists()


def test_missing_content_stops(tmp_path):
    cfg, interim, art, final = setup(tmp_path)
    (art / "features" / "T0" / "content.npy").unlink()
    with pytest.raises(FileNotFoundError, match="content.npy"):
        go(tmp_path, cfg, interim, art, final)
    assert not (art / "ranker_val.json").exists()
    # Content left out of build_ranker_table -> last_item_cos is 100% missing -> stop.
    inter, items = toy_events()
    t = build_ranker_table(pd.read_parquet(art / "candidates_T1.parquet"), inter, items, 200)
    with pytest.raises(SystemExit, match="last_item_cos"):
        rr.check_features(t, "T1")


def test_no_cold_rows_stops():
    t = random_table()
    t["is_cold"] = 0.0
    with pytest.raises(SystemExit, match="is_cold"):
        rr.check_features(t, "T0")


def test_expected_t0_count_mismatch_stops(tmp_path):
    cfg, interim, art, final = setup(tmp_path)
    with pytest.raises(SystemExit, match="STOP: expected"):
        go(tmp_path, cfg, interim, art, final, expect_t0=(999, 999))
    assert not (art / "ranker_val.json").exists()


def test_no_test_window_option():
    opts = {o for a in rr.parser()._actions for o in a.option_strings}
    assert not any("test" in o or "window" in o for o in opts)
