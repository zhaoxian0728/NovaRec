"""scripts/tune_two_tower.py on toy data (no real files, CPU, 2 epochs) + the pick rule."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from novarec.config import _merge, load_config
from novarec.models.two_tower import TwoTower

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tt = load("tune_two_tower", scripts / "tune_two_tower.py")
rm = load("run_mf_bpr_for_tune", scripts / "run_mf_bpr.py")
tra = load("tra_tune", Path(__file__).parent / "test_run_ablation.py")
RUNS = ["lr0.0003_wd1e-05_tau0.07", "lr0.0001_wd1e-05_tau0.07"]   # stage 1 never depends on picks


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def go(interim, art, tmp_path, cfg, **kw):
    return tt.run(str(interim), str(art), str(tmp_path / "tune.csv"), cfg,
                  expect_reference=kw.pop("expect_reference", None), **kw)


def test_full_search_then_skip_on_rerun(tmp_path, capsys):
    cfg = tra.cfg2()
    interim, art = tra.setup_main(tmp_path, cfg)
    (art / "ablation").mkdir()
    (art / "ablation" / "keep.pt").write_bytes(b"sentinel")
    before = {p: md5(p) for p in (art / "two_tower_T1.pt", art / "two_tower_T1_last.pt",
                                  art / "mf.pt", art / "ablation" / "keep.pt")}

    out = go(interim, art, tmp_path, cfg)
    text = capsys.readouterr().out
    runs = [p.name for p in (art / "tuning").iterdir()]
    assert len(runs) == 5 and set(RUNS) <= set(runs)
    hashes = {md5(art / "tuning" / r / "two_tower_T1.pt") for r in runs}
    assert len(hashes) == 5
    assert all((art / "tuning" / r / "two_tower_T1_last.pt").exists() for r in runs)
    assert {p: md5(p) for p in before} == before
    assert [p.name for p in (art / "ablation").iterdir()] == ["keep.pt"]

    df = pd.read_csv(tmp_path / "tune.csv")
    assert list(df["model"].unique()) == list(out["info"])
    assert set(df["model"]) == set(runs) | {tt.REFERENCE}
    assert {"best_epoch", "stage", "lr", "weight_decay", "tau", "Recall@100_lo",
            "Recall@100_diff", "NDCG@10_diff_hi"} <= set(df)
    assert df.loc[df["model"] == tt.REFERENCE, "Recall@100_diff"].isna().all()
    assert df.loc[df["model"] != tt.REFERENCE, "Recall@100_diff"].notna().any()
    for n in (1, 2, 3):
        assert f"Pick after stage {n}" in text
    assert "Saved" in text and "fixed_epochs" in text and "t1_checkpoint" in text
    assert out["pick"] in set(runs) | {tt.REFERENCE}
    assert "test window" not in text and "T2" not in text
    assert not list(art.rglob("two_tower_T0*")) and not list(art.rglob("two_tower_T2*"))

    # Re-run: every run is skipped, nothing rewritten, same table.
    mtimes = {p: p.stat().st_mtime_ns for p in (art / "tuning").rglob("*.pt")}
    go(interim, art, tmp_path, cfg, resume=True)
    text = capsys.readouterr().out
    assert text.count("skipping, already finished") == 5 and "training, checkpoints" not in text
    assert {p: p.stat().st_mtime_ns for p in mtimes} == mtimes
    assert pd.read_csv(tmp_path / "tune.csv").equals(df)

    # final.yaml: only the listed keys change, they are numbers, and the pick's checkpoint loads.
    path = out["final_path"]
    raw = yaml.safe_load(path.read_text())
    assert set(raw) == {"models", "final"} and set(raw["models"]) == {"two_tower"}
    assert set(raw["models"]["two_tower"]) == {"lr", "weight_decay", "tau", "id_dropout"}
    assert set(raw["final"]) == {"fixed_epochs", "t1_checkpoint"}
    assert all(isinstance(v, float) for v in raw["models"]["two_tower"].values())
    assert isinstance(raw["final"]["fixed_epochs"], int) and raw["final"]["fixed_epochs"] >= 1
    merged, default = load_config(str(path)), load_config()
    assert {k: v for k, v in merged.items() if k != "final"}.keys() == default.keys()
    for k in default:
        if k != "models":
            assert merged[k] == default[k]
    assert merged["models"]["mf_bpr"] == default["models"]["mf_bpr"]
    changed = {k for k in default["models"]["two_tower"]
               if merged["models"]["two_tower"][k] != default["models"]["two_tower"][k]}
    assert changed <= {"lr", "weight_decay", "tau", "id_dropout"}
    assert "fixed_epochs" not in merged["models"]["two_tower"]

    toy = _merge(cfg, raw)
    ckpt = art / raw["final"]["t1_checkpoint"]
    inter, items, cutoffs, item_index, feats = rm.load_inputs(str(interim), str(art))
    m = TwoTower().fit(inter, items, cutoffs=cutoffs, window="T1", item_index=item_index,
                       params=toy["models"]["two_tower"], seed=cfg["seed"], ckpt_dir=ckpt.parent,
                       from_checkpoint=True, features_dir=feats, verbose=False)
    assert m.best_epoch + 1 == raw["final"]["fixed_epochs"]


def test_sanity_check_stops_before_training(tmp_path):
    cfg = tra.cfg2()
    interim, art = tra.setup_main(tmp_path, cfg)
    with pytest.raises(SystemExit, match="does not reproduce"):
        go(interim, art, tmp_path, cfg, expect_reference={"all": 0.9999})
    assert not (art / "tuning").exists()


def diff(cold, all_):
    """Hand-made compare() output: (mean, lo, hi) for cold and all Recall@100."""
    rows = [{"slice": s, "metric": "Recall@100", "n_users": 10, "mean_diff": v[0],
             "ci_lo": v[1], "ci_hi": v[2]} for s, v in (("cold", cold), ("all", all_))]
    return pd.DataFrame(rows)


def test_warm_95_rule():
    warm = {"ref": 0.100, "a": 0.094, "b": 0.096}
    cold = {"ref": 0.01, "a": 0.50, "b": 0.02}           # a has best cold but warm < 95%
    assert tt.best_candidate(warm, cold) == "b"
    assert tt.best_candidate({"ref": 0.1, "a": 0.0951}, {"ref": 0.0, "a": 0.1}) == "a"  # just above 95%


def test_switch_rule():
    assert tt.should_switch(diff((0.01, 0.002, 0.02), (0.0, -0.001, 0.001)))[0]      # cold wins
    assert tt.should_switch(diff((0.0, -0.01, 0.01), (0.01, 0.001, 0.02)))[0]        # all wins
    keep, why = tt.should_switch(diff((0.01, -0.001, 0.02), (0.0, -0.001, 0.001)))
    assert not keep and "include 0" in why
    keep, why = tt.should_switch(diff((0.01, 0.002, 0.02), (-0.01, -0.02, -0.001)))
    assert not keep and "clearly worse on all" in why                                 # all loses


def test_validation_only_cli():
    opts = {o for a in tt.parser()._actions for o in a.option_strings}
    assert not any("test" in o or "window" in o for o in opts)
    assert sum(len(v) for _, v in tt.STAGES) == 5
