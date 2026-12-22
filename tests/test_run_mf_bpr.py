"""scripts/run_mf_bpr.py on toy data (no real files, CPU, 2 epochs)."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rm = load("run_mf_bpr", scripts / "run_mf_bpr.py")
trp = load("trp", Path(__file__).parent / "test_run_popularity.py")


def test_flow_on_toy_data(tmp_path, capsys):
    interim, art = trp.write_toy(tmp_path)
    cfg = dict(trp.CFG, models=dict(trp.CFG["models"],
                                    mf_bpr=dict(trp.CFG["models"]["mf_bpr"], epochs=2)))
    out = tmp_path / "val.csv"
    res = rm.run(str(interim), str(art), str(out), cfg)
    assert {r["name"] for r in res["results"].values()} == {"validation"}
    df = pd.read_csv(out)
    assert set(df["model"]) == {"Popularity", "ContentKNN", "MFBPR"}
    assert (art / "mf.pt").exists() and (art / "mf_last.pt").exists()
    text = capsys.readouterr().out
    assert "MFBPR minus ContentKNN" in text and "MFBPR minus Popularity" in text
    assert "test window" not in text

    again = rm.run(str(interim), str(art), str(out), cfg, resume=True)   # nothing left to train
    assert len(again["model"].history) == 2
