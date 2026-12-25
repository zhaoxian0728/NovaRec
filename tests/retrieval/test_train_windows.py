"""scripts/retrieval/train_windows.py on toy data (no real files, CPU, tiny network, 2 fixed epochs)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from novarec.config import _merge, load_config
from novarec.data import split
from novarec.models.two_tower import TwoTower

scripts = Path(__file__).resolve().parents[2] / "scripts"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tw = load("train_windows", scripts / "retrieval" / "train_windows.py")
rm = load("run_mf_bpr_for_tw", scripts / "retrieval" / "run_mf_bpr.py")
rp = load("run_popularity_for_tw", scripts / "retrieval" / "run_popularity.py")

CUT = {"window_start": 0, "T0": 100, "T1": 200, "T2": 300, "window_end": 400}
RUN = "lr0.01_wd1_tau0.05"
FINAL = {"models": {"two_tower": {"lr": 0.01, "weight_decay": 1.0, "tau": 0.05,
                                  "id_dropout": 0.3}},
         "final": {"fixed_epochs": 2, "t1_checkpoint": f"tuning/{RUN}/two_tower_T1.pt"}}


def base_cfg():
    c = load_config()
    c["eval"] = dict(c["eval"], bootstrap_samples=50)
    c["models"] = dict(c["models"])
    c["models"]["two_tower"] = dict(c["models"]["two_tower"], dim=8, hidden=16, batch_size=4)
    return c


def toy_events(seed=0):
    """30 users: 3 likes before T0 each, then 5 more items spread over all windows."""
    rng = np.random.default_rng(seed)
    first = {f"i{j:02d}": (5 if j < 12 else 150 if j < 15 else 250 if j < 18 else 350)
             for j in range(20)}
    rows = []
    for u in range(30):
        picks = rng.choice(20, size=8, replace=False)
        old = [j for j in picks if j < 12][:3]
        for j in old:
            rows.append((f"u{u:02d}", f"i{j:02d}", int(rng.integers(1, 100)), 1))
        for j in [j for j in picks if j not in old][:5]:
            lo = max(first[f"i{j:02d}"], 1)
            rows.append((f"u{u:02d}", f"i{j:02d}", int(rng.integers(lo, 400)),
                         int(rng.random() < 0.8)))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])
    items = pd.DataFrame({"item_id": list(first), "first_ts": list(first.values()),
                          "has_meta": [True] * 20})
    return inter, items


def write_toy(tmp_path, inter=None):
    ev, items = toy_events()
    inter = ev if inter is None else inter
    interim, art = tmp_path / "interim", tmp_path / "artifacts"
    interim.mkdir(parents=True)
    inter.to_parquet(interim / "interactions.parquet")
    items.to_parquet(interim / "items.parquet")
    index = {i: n for n, i in enumerate(sorted(items["item_id"]))}
    (art / "features").mkdir(parents=True)
    (art / "cutoffs.json").write_text(json.dumps(CUT))
    (art / "features" / "item_index.json").write_text(json.dumps(index))
    for k, w in enumerate(("T0", "T1", "T2")):
        d = art / "features" / w
        d.mkdir()
        rng = np.random.default_rng(10 + k)
        np.save(d / "content.npy", rng.normal(size=(len(index), 6)).astype("float32"))
        np.savez(d / "categories.npz", leaf=np.arange(len(index)) % 4, top=np.ones(len(index)))
    return interim, art


def setup(tmp_path, inter=None):
    """Toy data, final.yaml, the tuned T1 checkpoint (2 epochs) and sentinel files."""
    cfg = base_cfg()
    interim, art = write_toy(tmp_path, inter)
    final_path = tmp_path / "final.yaml"
    final_path.write_text(yaml.safe_dump(FINAL))
    merged = _merge(cfg, FINAL)
    data = rm.load_inputs(str(interim), str(art))
    TwoTower().fit(data[0], data[1], cutoffs=data[2], window="T1", item_index=data[3],
                   params=dict(merged["models"]["two_tower"], epochs=2), seed=cfg["seed"],
                   ckpt_dir=str(art / "tuning" / RUN), features_dir=data[4], verbose=False)
    (art / "two_tower_T1.pt").write_bytes(b"first_run")
    (art / "mf.pt").write_bytes(b"mf")
    (art / "ablation").mkdir()
    (art / "ablation" / "keep.pt").write_bytes(b"abl")
    return cfg, interim, art, final_path


def go(tmp_path, cfg, interim, art, final_path, **kw):
    kw.setdefault("tuning_csv", None)
    return tw.run(str(interim), str(art), cfg, final_path=final_path,
                  out_csv=str(tmp_path / "report.csv"), **kw)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def protected(art):
    return {p: md5(p) for p in [art / "two_tower_T1.pt", art / "mf.pt"]
            + sorted((art / "ablation").rglob("*")) + sorted((art / "tuning").rglob("*.pt"))}


def tuning_csv_from(report, path, shift=0.0):
    r = report[(report["window"] == "T1") & (report["measure"] == "Recall@100")]
    pd.DataFrame({"model": RUN, "slice": r["slice"], "Recall@100": r["value"] + shift,
                  "Recall@100_lo": r["ci_lo"] + shift, "Recall@100_hi": r["ci_hi"] + shift}
                 ).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------- tests
def test_full_run_candidates_and_rerun(tmp_path, capsys):
    cfg, interim, art, final_path = setup(tmp_path)
    before = protected(art)
    out = go(tmp_path, cfg, interim, art, final_path)
    text = capsys.readouterr().out
    inter, items, cutoffs, item_index, _ = rm.load_inputs(str(interim), str(art))

    for w in ("T0", "T1", "T2"):
        assert (art / "final" / f"two_tower_{w}.pt").exists()
    assert md5(art / "final" / "two_tower_T1.pt") == md5(art / "tuning" / RUN / "two_tower_T1.pt")
    assert not (art / "candidates_T2.parquet").exists()
    assert protected(art) == before                         # nothing outside final/ changed

    for w in ("T0", "T1"):
        c = pd.read_parquet(art / f"candidates_{w}.parquet")
        assert list(c.columns) == ["user_id", "item_id", "rank", "tt_score", "content_cos"]
        assert c["tt_score"].dtype == np.float32 and c["content_cos"].dtype == np.float32
        assert not c.duplicated(["user_id", "item_id"]).any()
        for _, g in c.groupby("user_id"):
            assert list(g["rank"]) == list(range(1, len(g) + 1))
            assert (np.diff(g["tt_score"].to_numpy()) <= 1e-6).all()
        seen = split.seen_items(inter, cutoffs[w])
        assert not any(i in seen.get(u, set()) for u, i in zip(c["user_id"], c["item_id"]))
        cold = set(items.loc[items["first_ts"] >= cutoffs[w], "item_id"])
        assert c["item_id"].isin(cold).any()                 # cold items can appear
        assert c["content_cos"].between(-1.0001, 1.0001).all()
    val = rp.prepare_window(inter, items, item_index, cutoffs, "validation", base_cfg())
    c1 = pd.read_parquet(art / "candidates_T1.parquet")
    assert set(val["user_ids"]) == set(c1["user_id"])       # every T1 evaluation user

    rep = out["report"]
    assert set(rep["window"]) == {"T0", "T1", "T2"}
    assert set(rep.loc[rep["window"] == "T2", "measure"]) == {"training_pairs", "epochs"}
    assert rep.loc[(rep["window"] == "T2") & (rep["measure"] == "epochs"), "value"].item() == 2
    assert {"Recall@100", "users_with_hit@100", "share_with_hit@500", "cold_positives@100",
            "cold_share_candidates"} <= set(rep.loc[rep["window"] == "T0", "measure"])
    t2_part = text.split("=== T2")[1]
    assert "Recall" not in t2_part and "users per slice" not in t2_part
    assert "test window" not in text
    for w in ("T0", "T2"):
        st = torch.load(art / "final" / f"two_tower_{w}_last.pt", weights_only=False)
        assert len(st["history"]) == 2 and st["epoch"] == 1

    # Re-run with --resume: T0/T2 skipped, files untouched, same candidates.
    mt = {p: p.stat().st_mtime_ns for p in (art / "final").glob("*.pt")}
    go(tmp_path, cfg, interim, art, final_path, resume=True)
    text = capsys.readouterr().out
    assert "T0: skipping" in text and "T2: skipping" in text and "training 2 epochs" not in text
    assert {p: p.stat().st_mtime_ns for p in mt} == mt
    assert pd.read_parquet(art / "candidates_T0.parquet").equals(out["candidates"]["T0"])


def test_same_seed_same_candidates(tmp_path):
    a = go(tmp_path / "a", *setup(tmp_path / "a"))
    b = go(tmp_path / "b", *setup(tmp_path / "b"))
    for w in ("T0", "T1"):
        assert a["candidates"][w].equals(b["candidates"][w])


def _train(tmp_path, w, inter, epochs=2):
    cfg = _merge(base_cfg(), FINAL)
    interim, art = write_toy(tmp_path, inter)
    data = rm.load_inputs(str(interim), str(art))
    common = {"cutoffs": data[2], "item_index": data[3], "seed": cfg["seed"],
              "features_dir": data[4], "verbose": False}
    params = dict(cfg["models"]["two_tower"], epochs=epochs)
    return tw.train_window(w, data[0], data[1], common, params, art / "final", False), data, \
        common, art


@pytest.mark.parametrize("w", ["T0", "T2"])
def test_events_after_cutoff_do_not_change_weights(tmp_path, w):
    inter, _ = toy_events()
    C = CUT[w]
    changed = inter.copy()
    late = changed["ts"] >= C
    changed.loc[late, "label"] = 1 - changed.loc[late, "label"]
    changed = pd.concat([changed, pd.DataFrame({"user_id": ["u00", "new"], "item_id": ["i01", "i02"],
                                                "ts": [C, C + 1], "label": [1, 1]})])
    m1 = _train(tmp_path / "a", w, inter)[0]
    m2 = _train(tmp_path / "b", w, changed)[0]
    s1, s2 = m1.model.state_dict(), m2.model.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_other_epoch_count_is_not_skipped(tmp_path, capsys):
    inter, _ = toy_events()
    m, data, common, art = _train(tmp_path, "T0", inter, epochs=3)       # an old 3-epoch run
    assert len(m.history) == 3
    params = dict(_merge(base_cfg(), FINAL)["models"]["two_tower"], epochs=2)
    capsys.readouterr()
    m2 = tw.train_window("T0", data[0], data[1], common, params, art / "final", True)
    assert "training 2 epochs" in capsys.readouterr().out          # retrained, not resumed
    assert len(m2.history) == 2
    m3 = tw.train_window("T0", data[0], data[1], common, dict(params, epochs=4), art / "final",
                         True)
    out = capsys.readouterr().out
    assert "training 4 epochs" in out and "(resuming)" in out and len(m3.history) == 4
    tw.train_window("T0", data[0], data[1], common, dict(params, epochs=4), art / "final", True)
    assert "T0: skipping" in capsys.readouterr().out
    other = dict(params, epochs=4, tau=0.2)                          # same epochs, new settings
    tw.train_window("T0", data[0], data[1], common, other, art / "final", True)
    assert "training 4 epochs" in capsys.readouterr().out


def test_sanity_check_tolerance(tmp_path, capsys):
    cfg, interim, art, final_path = setup(tmp_path)
    out = go(tmp_path, cfg, interim, art, final_path)
    ok = tuning_csv_from(out["report"], tmp_path / "tune_ok.csv", shift=0.00005)
    go(tmp_path, cfg, interim, art, final_path, tuning_csv=ok)
    assert "PASS" in capsys.readouterr().out

    cfg, interim, art, final_path = setup(tmp_path / "bad")
    bad = tuning_csv_from(out["report"], tmp_path / "tune_bad.csv", shift=0.001)
    with pytest.raises(SystemExit, match="STOP"):
        go(tmp_path, cfg, interim, art, final_path, tuning_csv=bad)
    assert not (art / "final" / "two_tower_T0.pt").exists()
    assert not (art / "candidates_T1.parquet").exists()


def test_missing_final_yaml_fails_clearly(tmp_path):
    cfg, interim, art, _ = setup(tmp_path)
    with pytest.raises(FileNotFoundError, match="final.yaml not found"):
        go(tmp_path, cfg, interim, art, tmp_path / "nope" / "final.yaml")
    assert not (art / "final").exists()


def test_t1_checkpoint_with_other_epochs_is_rejected(tmp_path):
    cfg, interim, art, final_path = setup(tmp_path)
    final_path.write_text(yaml.safe_dump(_merge(FINAL, {"final": {"fixed_epochs": 3}})))
    with pytest.raises(ValueError, match="fixed_epochs"):
        go(tmp_path, cfg, interim, art, final_path)


def test_no_test_window_option():
    opts = {o for a in tw.parser()._actions for o in a.option_strings}
    assert not any("test" in o or "window" in o or "config" in o for o in opts)
    assert "T2" not in tw.CAND_WINDOWS


def test_score_items_match_recommend_order(tmp_path):
    _, interim, art, _ = setup(tmp_path)
    inter, items, cutoffs, item_index, feats = rm.load_inputs(str(interim), str(art))
    from novarec.models.content_knn import ContentKNN
    knn = ContentKNN().fit(inter, items, cutoffs=cutoffs, window="T1", item_index=item_index,
                           features_dir=feats)
    users = sorted(inter["user_id"].unique())[:5] + ["nobody"]
    recs = knn.recommend(users, 10, split.seen_items(inter, cutoffs["T1"]))
    cos = knn.score_items(users, recs)
    assert np.isnan(cos[-1]).all() and np.isnan(cos[recs < 0]).all()
    ok = cos[:-1][~np.isnan(cos[:-1])]
    assert ok.dtype == np.float32 and len(ok) > 0
    for row in cos[:-1]:
        r = row[~np.isnan(row)]
        assert (np.diff(r) <= 1e-6).all()
