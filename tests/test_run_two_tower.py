"""scripts/run_two_tower.py on toy data (no real files, CPU, 2 epochs)."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = load("run_two_tower", scripts / "run_two_tower.py")
rm = load("run_mf_bpr_for_tt", scripts / "run_mf_bpr.py")
trp = load("trp_tt", Path(__file__).parent / "test_run_popularity.py")


def cfg2():
    c = dict(trp.CFG)
    c["models"] = {k: dict(v, epochs=2) if isinstance(v, dict) and "epochs" in v else v
                   for k, v in c["models"].items()}
    c["models"]["two_tower"] = dict(c["models"]["two_tower"], batch_size=4, hidden=16, dim=8)
    return c


def test_flow_on_toy_data(tmp_path, capsys):
    interim, art = trp.write_toy(tmp_path)
    cfg = cfg2()
    rm.run(str(interim), str(art), str(tmp_path / "mf.csv"), cfg)          # Day 4: makes mf.pt
    out = tmp_path / "val.csv"
    res = rt.run(str(interim), str(art), str(out), cfg)
    assert {r["name"] for r in res["results"].values()} == {"validation"}
    df = pd.read_csv(out)
    assert set(df["model"]) == {"Popularity", "ContentKNN", "MFBPR", "TwoTower"}
    assert (art / "two_tower_T1.pt").exists() and (art / "two_tower_T1_last.pt").exists()
    text = capsys.readouterr().out
    assert "TwoTower minus MFBPR" in text and "TwoTower minus ContentKNN" in text
    assert "Loaded" in text and "mf.pt" in text                            # MF not retrained
    assert "test window" not in text


def test_missing_mf_checkpoint_fails_clearly(tmp_path):
    interim, art = trp.write_toy(tmp_path)
    with pytest.raises(FileNotFoundError, match="run_mf_bpr.py first"):
        rt.run(str(interim), str(art), str(tmp_path / "val.csv"), cfg2())
