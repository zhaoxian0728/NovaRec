"""Day 8a: scripts/run_rerank.py end to end on toy data (CPU). The Day 7b toy run makes
ranked_T1.parquet and val_ranker.csv first."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_run_ranker import go, setup

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_rerank", ROOT / "scripts" / "run_rerank.py")
rk = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT / "scripts"))
spec.loader.exec_module(rk)


@pytest.fixture
def ranked_run(tmp_path, capsys):
    cfg, interim, art, final = setup(tmp_path)
    go(tmp_path, cfg, interim, art, final)              # Day 7b on toy data
    capsys.readouterr()
    return cfg, interim, art, final, tmp_path / "reports"


def rerank(cfg, interim, art, final, rep):
    return rk.run(str(interim), str(art), dict(cfg), final_path=final, reports=str(rep))


def test_full_flow(ranked_run, capsys):
    cfg, interim, art, final, rep = ranked_run
    real_final = ROOT / "configs" / "final.yaml"
    before = (final.read_bytes(), real_final.read_bytes())
    out = rerank(cfg, interim, art, final, rep)
    text = capsys.readouterr().out
    assert (final.read_bytes(), real_final.read_bytes()) == before     # final.yaml untouched

    csv, png = rep / "val_rerank.csv", rep / "figures" / "val_rerank.png"
    assert csv.stat().st_size > 0 and png.stat().st_size > 0
    df = pd.read_csv(csv)
    lam = out["lambda"]
    stages = {"A_two_tower", "B_ranker", "C_mmr_0.7", "C_mmr_0.85", "C_mmr_1.0",
              f"D_mmr_{lam}_rules"}
    assert set(df["model"]) == stages and lam in rk.LAMBDAS
    assert {"NDCG@10_diff_vs_B", "Recall@10_diff_vs_C_lo", "diversity_diff_vs_B_hi",
            "diversity", "coverage", "cold_share", "distinct_leaf"} <= set(df.columns)
    d_all = df[(df["model"] == f"D_mmr_{lam}_rules") & (df["slice"] == "all")].iloc[0]
    assert not np.isnan(d_all["NDCG@10_diff_vs_C"]) and not np.isnan(d_all["diversity_diff_vs_C"])
    assert np.isnan(df[df["model"] == "B_ranker"]["NDCG@10_diff_vs_B"]).all()
    r100 = df.groupby("slice")["Recall@100"].nunique()
    assert (r100 == 1).all()                                           # Recall@100 never changes

    recs = out["recs"]
    for s, r in recs.items():
        assert r.shape[1] >= 100
        assert np.array_equal(np.sort(r, axis=1), np.sort(recs["B_ranker"], axis=1)), s
    assert np.array_equal(recs["C_mmr_1.0"], recs["B_ranker"])

    for s in ("Choosing lambda", "Chosen lambda", "use_rules:", "rerank:\n  mmr_lambda:",
              "Sanity check: C at lam=1.0 equals B for every user: PASS",
              "Sanity check: category cap", "users differ (allowed 2): PASS"):
        assert s in text, s
    assert "FAIL" not in text
    printed = text.replace(str(ROOT), "").replace(str(rep.parent), "")
    assert "T2" not in printed and "test" not in printed.lower(), \
        [ln for ln in printed.splitlines() if "T2" in ln or "test" in ln.lower()]


def test_missing_ranked_file_names_the_script(ranked_run):
    cfg, interim, art, final, rep = ranked_run
    (art / "ranked_T1.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="run_ranker.py"):
        rerank(cfg, interim, art, final, rep)
    assert not (rep / "val_rerank.csv").exists()


def test_missing_val_ranker_names_the_script(ranked_run):
    cfg, interim, art, final, rep = ranked_run
    (rep / "val_ranker.csv").unlink()
    with pytest.raises(FileNotFoundError, match="run_ranker.py"):
        rerank(cfg, interim, art, final, rep)


def test_ab_mismatch_with_val_ranker_stops(ranked_run):
    cfg, interim, art, final, rep = ranked_run
    df = pd.read_csv(rep / "val_ranker.csv")
    df.loc[df["model"] == "B_ranker", "NDCG@10"] += 0.01
    df.to_csv(rep / "val_ranker.csv", index=False)
    with pytest.raises(SystemExit, match="B_ranker does not match"):
        rerank(cfg, interim, art, final, rep)


def test_no_test_window_option():
    opts = {o for a in rk.parser()._actions for o in a.option_strings}
    assert not any("test" in o or "window" in o for o in opts)
