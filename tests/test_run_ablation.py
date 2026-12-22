"""scripts/run_ablation.py on toy data (no real files, CPU, 2 epochs)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from novarec.models.two_tower import TwoTower

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ra = load("run_ablation", scripts / "run_ablation.py")
rm = load("run_mf_bpr_for_abl", scripts / "run_mf_bpr.py")
trp = load("trp_abl", Path(__file__).parent / "test_run_popularity.py")
TRAINED = [v for v in ra.VARIANTS if v != ra.REFERENCE]


def cfg2():
    c = dict(trp.CFG)
    c["models"] = dict(c["models"])
    c["models"]["two_tower"] = dict(c["models"]["two_tower"], epochs=2, batch_size=4, hidden=16,
                                    dim=8, **ra.VARIANTS[ra.REFERENCE])
    return c


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def setup_main(tmp_path, cfg):
    """Toy data + the Day 5a main checkpoint (hybrid_p03) + a sentinel mf.pt."""
    interim, art = trp.write_toy(tmp_path)
    inter, items, cutoffs, item_index, feats = rm.load_inputs(str(interim), str(art))
    prep = rm.validation_prep(inter, items, item_index, cutoffs, cfg)
    TwoTower().fit(inter, items, cutoffs=cutoffs, window="T1", item_index=item_index,
                   params=cfg["models"]["two_tower"], seed=cfg["seed"], ckpt_dir=str(art),
                   eval_fn=rm.make_eval_fn(prep, cfg), features_dir=feats, verbose=False)
    (art / "mf.pt").write_bytes(b"sentinel")
    return interim, art


def go(interim, art, tmp_path, cfg, **kw):
    return ra.run(str(interim), str(art), str(tmp_path / "abl.csv"),
                  str(tmp_path / "fig" / "abl.png"), cfg, **kw)


def test_all_variants_then_skip_on_rerun(tmp_path, capsys):
    cfg = cfg2()
    interim, art = setup_main(tmp_path, cfg)
    main_before, mf_before = md5(art / "two_tower_T1.pt"), md5(art / "mf.pt")

    go(interim, art, tmp_path, cfg)
    text = capsys.readouterr().out
    df = pd.read_csv(tmp_path / "abl.csv")
    assert list(df["model"].unique()) == list(ra.VARIANTS)
    assert set(df["slice"]) >= {"all", "cold", "longtail", "warm"}
    assert {"best_epoch", "n_users", "Recall@100", "Recall@100_lo", "NDCG@10_hi"} <= set(df)
    assert (tmp_path / "fig" / "abl.png").stat().st_size > 0
    for v in TRAINED:
        assert f"{v} minus hybrid_p03" in text
    assert "Recall@10 " not in text.split("Paired difference")[1]      # only R@100 and NDCG@10
    assert "test window" not in text and "T2" not in text

    # Own folders, distinct files, main checkpoints untouched, reference not retrained.
    hashes = set()
    for v in TRAINED:
        d = art / "ablation" / v
        assert (d / "two_tower_T1.pt").exists() and (d / "two_tower_T1_last.pt").exists()
        hashes.add(md5(d / "two_tower_T1.pt"))
    assert len(hashes) == len(TRAINED)
    assert not (art / "ablation" / ra.REFERENCE).exists()
    assert md5(art / "two_tower_T1.pt") == main_before and md5(art / "mf.pt") == mf_before
    assert not list(art.glob("two_tower_T0*")) and not list(art.glob("two_tower_T2*"))

    # Re-run: every finished variant is skipped and its files are not rewritten.
    mtimes = {p: p.stat().st_mtime_ns for p in (art / "ablation").rglob("*.pt")}
    go(interim, art, tmp_path, cfg, resume=True)
    text = capsys.readouterr().out
    for v in TRAINED:
        assert f"{v}: skipping, already finished" in text
    assert "training, checkpoints" not in text
    assert {p: p.stat().st_mtime_ns for p in mtimes} == mtimes
    assert pd.read_csv(tmp_path / "abl.csv").equals(df)


def test_variants_subset_and_interrupted_variant(tmp_path, capsys):
    cfg = cfg2()
    interim, art = setup_main(tmp_path, cfg)
    res = go(interim, art, tmp_path, cfg, variants=["id_only"])
    assert set(res["results"]) == {"id_only", "hybrid_p03"}
    assert [p.name for p in (art / "ablation").iterdir()] == ["id_only"]
    # A half-written best file means "not finished": the variant trains again.
    (art / "ablation" / "id_only" / "two_tower_T1.pt").write_bytes(b"broken")
    capsys.readouterr()
    go(interim, art, tmp_path, cfg, variants=["id_only"], resume=True)
    assert "id_only: training" in capsys.readouterr().out


def test_missing_main_checkpoint_fails_clearly(tmp_path):
    interim, art = trp.write_toy(tmp_path)
    with pytest.raises(FileNotFoundError, match="run_two_tower.py first"):
        go(interim, art, tmp_path, cfg2(), variants=["hybrid_p03"])


def test_validation_only_cli():
    opts = {o for a in ra.parser()._actions for o in a.option_strings}
    assert not any("test" in o or "window" in o for o in opts)
    assert ra.VARIANTS["id_only"]["id_dropout"] == 0.0
