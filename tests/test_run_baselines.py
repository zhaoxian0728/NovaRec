"""scripts/run_baselines.py on toy data (no real files)."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))


def load(name):
    spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = load("run_baselines")
_t = importlib.util.spec_from_file_location("trp", Path(__file__).parent / "test_run_popularity.py")
trp = importlib.util.module_from_spec(_t)
_t.loader.exec_module(trp)


def test_flow_on_toy_data(tmp_path, capsys):
    interim, art = trp.write_toy(tmp_path)
    out = tmp_path / "val.csv"
    results = rb.run(str(interim), str(art), str(out), trp.CFG, expect_pop_r100=None)
    assert [r["name"] for r in results.values()] == ["validation", "validation"]
    assert set(results) == {"Popularity", "ContentKNN"}
    df = pd.read_csv(out)
    assert set(df["model"]) == {"Popularity", "ContentKNN"}
    assert {"all", "cold", "longtail", "warm"} <= set(df["slice"])
    assert {"Recall@100", "Recall@100_lo", "Recall@100_hi", "unstable"} <= set(df.columns)
    # (the toy catalog is smaller than k=100, so Popularity fills its list with cold items too)
    assert df[(df.model == "ContentKNN") & (df.slice == "cold")]["Recall@100"].iloc[0] > 0
    text = capsys.readouterr().out
    assert "Paired difference" in text and "test window" not in text


def test_sample_only_data_fails_clearly(tmp_path):
    (tmp_path / "interim" / "sample").mkdir(parents=True)
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "interim" / "sample" / "interactions.parquet")
    with pytest.raises(FileNotFoundError, match="Full-run outputs not found"):
        rb.run(str(tmp_path / "interim"), str(tmp_path), str(tmp_path / "o.csv"), trp.CFG)
