"""scripts/retrieval/run_popularity.py on toy data (no real files, the log goes to tmp_path)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novarec.config import load_config

spec = importlib.util.spec_from_file_location(
    "run_popularity", Path(__file__).resolve().parents[2] / "scripts" / "retrieval" / "run_popularity.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

CUT = {"window_start": 0, "T0": 100, "T1": 200, "T2": 300, "window_end": 400}
CFG = load_config()
CFG["eval"] = dict(CFG["eval"], bootstrap_samples=50)


def ev(u, i, ts, label=1):
    return {"user_id": u, "item_id": i, "ts": ts, "label": label}


def write_toy(tmp_path):
    rows = [ev(f"u{n}", "a", 10 * n) for n in range(1, 7)]          # a: 6 positives (warm)
    rows += [ev("u1", "b", 70), ev("u2", "b", 80), ev("u3", "c", 90), ev("u7", "c", 95),
             ev("u7", "b", 96, label=0), ev("u8", "d", 50, label=0)]
    rows += [ev("u1", "n", 250), ev("u3", "b", 260), ev("u7", "a", 270)]     # validation targets
    items = pd.DataFrame({"item_id": ["a", "b", "c", "d", "n", "z"],
                          "first_ts": [5, 5, 5, 5, 210, 350], "has_meta": [True] * 6})
    interim, art = tmp_path / "interim", tmp_path / "artifacts"
    interim.mkdir()
    pd.DataFrame(rows).to_parquet(interim / "interactions.parquet")
    items.to_parquet(interim / "items.parquet")
    index = {i: n for n, i in enumerate(sorted(items["item_id"]))}
    (art / "features").mkdir(parents=True)
    (art / "cutoffs.json").write_text(json.dumps(CUT))
    (art / "features" / "item_index.json").write_text(json.dumps(index))
    rng = np.random.default_rng(0)
    for w in ("T1",):
        d = art / "features" / w
        d.mkdir()
        np.save(d / "content.npy", rng.normal(size=(len(index), 4)).astype("float32"))
        np.savez(d / "categories.npz", leaf=np.arange(len(index)), top=np.ones(len(index)))
    return interim, art


def test_full_flow_on_toy_data(tmp_path, capsys):
    interim, art = write_toy(tmp_path)
    notes = tmp_path / "notes.md"
    results = rp.run(str(interim), str(art), str(notes), CFG)
    assert [r["name"] for r in results] == ["validation"]      # no test window
    val = results[0]

    nv = val["res"].n_users
    assert (nv["all"], nv["cold"], nv["longtail"], nv["warm"]) == (3, 1, 1, 1)
    t = rp.slice_table(val["res"])
    assert list(t.columns) == ["n_users", "Recall@100", "Recall@10", "NDCG@10", "unstable"]
    assert t.loc["cold", "unstable"]                      # 1 cold user < 1000
    assert t.loc["longtail", "Recall@10"] == 1.0          # u3 wants b, b is the top unseen item
    assert t.loc["warm", "Recall@10"] == 1.0              # u7 wants a (6 positives, top item)
    assert set(val["beyond"]) == {"diversity", "distinct_leaf", "cold_share", "coverage"}
    assert 0 <= val["beyond"]["coverage"] <= 1

    out = capsys.readouterr().out
    assert "validation window" in out and "test window" not in out
    text = notes.read_text(encoding="utf-8")
    added = [ln for ln in text.splitlines() if ln.strip()]
    assert 3 <= len(added) - 1 <= 5                       # header + 3 to 5 lines
    assert "- validation (" in text and "- test (" not in text      # no test-window result


def test_sample_only_data_fails_clearly(tmp_path):
    (tmp_path / "interim" / "sample").mkdir(parents=True)
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "interim" / "sample" / "interactions.parquet")
    with pytest.raises(FileNotFoundError, match="Full-run outputs not found"):
        rp.run(str(tmp_path / "interim"), str(tmp_path), str(tmp_path / "n.md"), CFG)
