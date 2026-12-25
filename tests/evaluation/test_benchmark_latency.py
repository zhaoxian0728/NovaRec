"""Day 9c: latency benchmark script on the toy serving folder (no real data)."""
import csv
import importlib.util

import numpy as np
import pytest

from novarec.config import ROOT
from tests.serving import test_serving as ts

toy = ts.toy   # Day 9a's toy serving folder fixture

spec = importlib.util.spec_from_file_location("benchmark_latency",
                                              ROOT / "scripts" / "evaluation" / "benchmark_latency.py")
bl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bl)


def test_summarize_known_numbers():
    s = bl.summarize(range(1, 101))                    # 1..100
    assert s["n"] == 100 and s["mean"] == pytest.approx(50.5) and s["max"] == 100
    # linear interpolation: position q/100 * (n-1) in the sorted list
    assert s["p50"] == pytest.approx(50.5)
    assert s["p95"] == pytest.approx(95.05)
    assert s["p99"] == pytest.approx(99.01)
    s = bl.summarize([10, 20, 30, 40, 1000])           # the slow request is kept
    assert s["mean"] == pytest.approx(220.0) and s["p50"] == 30 and s["max"] == 1000
    assert s["p95"] == pytest.approx(40 + 0.8 * 960)   # position 3.8
    with pytest.raises(ValueError):
        bl.summarize([])


def test_verdict_boundary():
    assert bl.verdict(49.9) == "PASS"
    assert bl.verdict(50.0) == "FAIL"                  # exactly 50 ms is a FAIL
    assert bl.verdict(50.1) == "FAIL"


def test_pick_users():
    ids = [f"u{j}" for j in range(30)]
    a, w = bl.pick_users(ids, 10, 5, seed=42)
    assert len(a) == 10 and len(w) == 5 and not set(a) & set(w) and len(set(a)) == 10
    assert (a, w) == bl.pick_users(ids, 10, 5, seed=42)        # same seed, same users
    assert a != bl.pick_users(ids, 10, 5, seed=1)[0]
    with pytest.raises(ValueError):
        bl.pick_users(ids, 26, 5, seed=42)


def test_end_to_end_writes_csv_and_figure(toy, tmp_path, capsys):
    out_csv, out_fig = tmp_path / "latency.csv", tmp_path / "fig" / "latency.png"
    r = bl.main(["--serving", str(toy["out"]), "--n-users", "5", "--n-warmup", "3",
                 "--csv", str(out_csv), "--fig", str(out_fig)])
    assert r["proc"].poll() is not None                # server stopped after a normal run
    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(x["measurement"], x["stage"]) for x in rows] == [
        ("pipeline", "retrieval"), ("pipeline", "rank"), ("pipeline", "rerank"),
        ("pipeline", "total"), ("api", "http_total"), ("api", "overhead")]
    for x in rows:
        assert x["n_requests"] == "5" and x["n_warmup"] == "3"
        assert x["catalog_size"] == str(ts.N_ITEMS - 1) and x["cpu"] and x["faiss"]
        vals = [float(x[f"{s}_ms"]) for s in bl.STATS if s != "mean"]
        assert vals == sorted(vals)                    # p50 <= p95 <= p99 <= max
        assert x["verdict_api_p95"] == r["verdict"]
    assert out_fig.exists() and out_fig.stat().st_size > 1000
    out = capsys.readouterr().out
    assert "Criterion 3:" in out and "not a load test" in out and "3 warm-up" in out
    assert np.isfinite(r["api_p95"])


def test_server_stopped_after_error_inside_block(toy):
    procs = []
    with pytest.raises(RuntimeError, match="boom"), bl.run_server(toy["out"]) as (proc, _):
        procs.append(proc)
        assert proc.poll() is None                     # it really ran
        raise RuntimeError("boom")
    assert procs[0].poll() is not None


def test_server_stopped_when_files_not_loaded(tmp_path, monkeypatch):
    started = []
    real = bl.subprocess.Popen

    def spy(*args, **kw):
        p = real(*args, **kw)
        started.append(p)
        return p

    monkeypatch.setattr(bl.subprocess, "Popen", spy)
    with pytest.raises(RuntimeError, match="did not load"), bl.run_server(tmp_path / "empty"):
        pass
    assert started and started[0].poll() is not None
