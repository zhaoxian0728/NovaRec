"""Day 9c. Latency benchmark: how long one /recommend request takes on this laptop's CPU.

Usage (repo root, Windows):  .venv\\Scripts\\python.exe scripts\\benchmark_latency.py

It measures the same random known users (seed from the config) twice, one request at a time:
  1. PIPELINE: Pipeline.recommend called directly; stage times come from its own timings_ms.
  2. API: the same requests over HTTP to a real uvicorn server on 127.0.0.1 that this script
     starts on a free port and always stops at the end (also after an error).
Criterion 3 (docs/01): p95 API latency < 50 ms on CPU, all three stages. Only measures:
nothing in the pipeline, the API or artifacts/ is changed.

Plain words
-----------
* latency = time for one request, in milliseconds (ms).
* p95 = the 95th percentile: 95% of requests were this fast or faster. p50 = the median.
  np.percentile interpolates linearly between the two nearest sorted values.
* warm-up = requests made before measuring, so one-time costs (first memory reads, lazy
  set-up inside libraries) are not counted. They use other users and are thrown away.
* keep-alive = the client keeps one TCP connection open and reuses it for every request.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

from novarec.config import ROOT, load_config

LIMIT_MS = 50.0
STAGES = ("retrieval", "rank", "rerank", "total")
STATS = ("mean", "p50", "p95", "p99", "max")
HONEST = ("This is one user at a time on a local machine, without network delay, so it is not "
          "a load test: many users at once, or a real network, would be slower.")
FIXES = {   # cheapest fix per stage, printed on FAIL only (never implemented here)
    "retrieval": "limit FAISS to 1 thread (faiss.omp_set_num_threads(1)); OpenMP start-up "
                 "costs more than it saves for ONE query of 64 numbers.",
    "rank": "limit XGBoost to 1 thread (booster.set_param('nthread', 1)) or use "
            "booster.inplace_predict to skip building a DMatrix for 100 rows.",
    "rerank": "compute the MMR similarities only for the 100 candidates (it should already); "
              "check content vectors are float32 and contiguous.",
    "overhead": "turn off uvicorn's per-request access log (--no-access-log) and return "
                "fewer fields; the HTTP layer, not the model, is the cost.",
}


# ---------------------------------------------------------------------- statistics
def summarize(ms) -> dict:
    """n, mean, p50, p95, p99, max of a list of ms. Nothing is removed (no outlier cut)."""
    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no timings to summarize")
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(p50), "p95": float(p95),
            "p99": float(p99), "max": float(a.max())}


def verdict(p95_ms: float, limit: float = LIMIT_MS) -> str:
    """PASS only if p95 is strictly below the limit (exactly 50 ms is a FAIL)."""
    return "PASS" if p95_ms < limit else "FAIL"


def pick_users(user_ids, n: int, n_warmup: int, seed: int) -> tuple[list[str], list[str]]:
    """(measured users, warm-up users): n + n_warmup distinct users drawn with the seed."""
    ids = [str(u) for u in user_ids]
    if n < 1 or n_warmup < 0:
        raise ValueError("need n >= 1 and n_warmup >= 0")
    if n + n_warmup > len(ids):
        raise ValueError(f"need {n + n_warmup} distinct users, the serving folder has {len(ids)}.")
    rows = np.random.default_rng(seed).choice(len(ids), n + n_warmup, replace=False)
    picked = [ids[r] for r in rows]
    return picked[:n], picked[n:]


# ---------------------------------------------------------------------- machine details
def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _os_name() -> str:
    """Python 3.11 calls every Windows build "10"; builds >= 22000 are Windows 11."""
    if sys.platform != "win32":
        return platform.platform()
    _, build, _, _ = platform.win32_ver()
    major = 11 if int(build.split(".")[-1] or 0) >= 22000 else 10
    edition = getattr(platform, "win32_edition", lambda: "")() or ""
    return f"Windows {major} {edition} (build {build})".replace("  ", " ")


def machine_info(catalog_size: int, n_users: int, k: int, seed: int) -> dict:
    import faiss
    import xgboost as xgb
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.1f} GB"
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        ram, physical = "unknown", "unknown"
    try:
        from threadpoolctl import threadpool_info
        pools = sorted({f"{p.get('internal_api')}={p.get('num_threads')}"
                        for p in threadpool_info()})
    except ImportError:
        pools = ["unknown"]
    env = {v: os.environ.get(v, "unset") for v in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "cpu": _cpu_name(), "physical_cores": physical, "logical_cores": os.cpu_count(),
        "ram": ram, "os": _os_name(), "python": platform.python_version(),
        "faiss": faiss.__version__, "xgboost": xgb.__version__, "numpy": np.__version__,
        "threads": ("default (not changed); faiss omp_max_threads="
                    f"{faiss.omp_get_max_threads()}; pools {' '.join(pools)}; "
                    f"xgboost nthread=default (all cores); "
                    + " ".join(f"{k_}={v}" for k_, v in env.items())),
        "catalog_size": int(catalog_size), "n_known_users": int(n_users), "k": int(k),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------- pipeline
def bench_pipeline(pipe, users, warm, k: int) -> dict[str, list[float]]:
    """Warm-up, then one Pipeline.recommend per user; its own stage timings in ms."""
    for u in warm:
        pipe.recommend(u, k)
    out = {s: [] for s in STAGES}
    for u in users:
        t = pipe.recommend(u, k)["timings_ms"]
        for s in STAGES:
            out[s].append(float(t[s]))
    return out


# ---------------------------------------------------------------------- server
def free_port() -> int:
    """A port nobody listens on right now (the OS picks it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(15)


@contextlib.contextmanager
def run_server(serving_dir, port: int | None = None, timeout: float = 180.0):
    """Start uvicorn with default settings on 127.0.0.1, wait until /info says loaded, yield
    (process, base url). The process is ALWAYS stopped when the block ends, also on error."""
    port = port or free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, NOVAREC_SERVING_DIR=str(serving_dir))
    with tempfile.TemporaryFile(mode="w+b") as log:   # server output (access log included)
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "novarec.serve.api:app",
                                 "--host", "127.0.0.1", "--port", str(port)],
                                cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)

        def tail() -> str:
            log.seek(0)
            return log.read().decode("utf-8", "replace")[-2000:]

        try:
            start = time.perf_counter()
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"the server stopped while starting:\n{tail()}")
                try:
                    info = requests.get(base + "/info", timeout=5).json()
                    if info.get("loaded"):
                        break
                    raise RuntimeError(f"the server runs but did not load the serving files: "
                                       f"{info.get('message')}")
                except requests.ConnectionError:
                    pass
                if time.perf_counter() - start > timeout:
                    raise RuntimeError(f"the server was not ready after {timeout:.0f} s:\n"
                                       f"{tail()}")
                time.sleep(0.25)
            yield proc, base
        finally:
            _stop(proc)


def bench_api(base: str, users, warm, k: int) -> dict[str, list[float]]:
    """Warm-up, then one GET /recommend per user over ONE reused connection. Client time =
    send request -> full JSON answer parsed. overhead = client time - server pipeline total."""
    out = {"http_total": [], "overhead": []}
    with requests.Session() as s:
        def call(u):
            t0 = time.perf_counter()
            r = s.get(base + "/recommend", params={"user_id": u, "k": k}, timeout=30)
            j = r.json()
            t1 = time.perf_counter()
            if r.status_code != 200:
                raise RuntimeError(f"/recommend for {u!r} gave {r.status_code}: {j}")
            return (t1 - t0) * 1000, float(j["timings_ms"]["total"])

        for u in warm:
            call(u)
        for u in users:
            ms, server_total = call(u)
            out["http_total"].append(ms)
            out["overhead"].append(ms - server_total)
    return out


# ---------------------------------------------------------------------- outputs
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(path: Path, rows: list[dict]) -> None:
    """Grouped bars: p50 and p95 per stage and for the API, with the 50 ms limit line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    want = [("pipeline", "retrieval", "Retrieval\n(FAISS)"),
            ("pipeline", "rank", "Rank\n(features + XGBoost)"),
            ("pipeline", "rerank", "Re-rank\n(MMR)"),
            ("pipeline", "total", "Pipeline\ntotal"),
            ("api", "http_total", "API over HTTP\n(client time)")]
    by = {(r["measurement"], r["stage"]): r for r in rows}
    labels = [w[2] for w in want]
    p50 = [by[w[:2]]["p50_ms"] for w in want]
    p95 = [by[w[:2]]["p95_ms"] for w in want]
    text, muted = "#191919", "#666666"
    x = np.arange(len(want))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for off, vals, name, color in ((-0.19, p50, "p50 (median)", "#257de0"),
                                   (0.19, p95, "p95", "#f47230")):
        bars = ax.bar(x + off, vals, width=0.36, color=color, label=name,
                      edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8, color=text)
    ax.axhline(LIMIT_MS, color=muted, linestyle="--", linewidth=1.5)
    ax.text(len(want) - 0.5, LIMIT_MS, "limit: p95 < 50 ms (criterion 3)", ha="right",
            va="bottom", fontsize=8, color=muted)
    ax.set_xticks(x, labels, fontsize=8, color=text)
    ax.set_ylabel("ms per request", color=text)
    ax.set_ylim(0, max(LIMIT_MS, max(p95)) * 1.15)
    n = rows[0]["n_requests"]
    ax.set_title(f"NovaRec latency on CPU, {n} requests one at a time (k = {rows[0]['k']})",
                 fontsize=10, color=text, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=muted)
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _table(rows: list[dict]) -> str:
    head = f"{'measurement':<12}{'stage':<12}" + "".join(f"{s + ' ms':>10}" for s in STATS)
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['measurement']:<12}{r['stage']:<12}"
                     + "".join(f"{r[s + '_ms']:>10.2f}" for s in STATS))
    return "\n".join(lines)


# ---------------------------------------------------------------------- main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serving", default=str(ROOT / "artifacts" / "serving"))
    ap.add_argument("--n-users", type=int, default=1000)
    ap.add_argument("--n-warmup", type=int, default=50)
    ap.add_argument("--csv", default=str(ROOT / "reports" / "latency.csv"))
    ap.add_argument("--fig", default=str(ROOT / "reports" / "figures" / "latency.png"))
    ap.add_argument("--config", default=None, help="optional override yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    seed, k = int(cfg["seed"]), int(cfg["serve"]["top_k"])

    from novarec.serve.pipeline import Pipeline  # loads xgboost/faiss; keep --help fast
    print(f"Loading the serving files from {a.serving} ...", flush=True)
    pipe = Pipeline(a.serving)
    user_ids = list(pipe.user_row)
    users, warm = pick_users(user_ids, a.n_users, a.n_warmup, seed)
    info = machine_info(len(pipe.catalog_idx), len(user_ids), k, seed)

    print(f"PIPELINE: {len(warm)} warm-up requests, then {len(users)} measured ...", flush=True)
    pipe_ms = bench_pipeline(pipe, users, warm, k)
    del pipe            # free ~400 MB before the server loads its own copy
    gc.collect()

    print("API: starting uvicorn on 127.0.0.1 ...", flush=True)
    with run_server(a.serving) as (proc, base):
        print(f"API: server ready at {base}; {len(warm)} warm-up requests, then "
              f"{len(users)} measured over one connection ...", flush=True)
        api_ms = bench_api(base, users, warm, k)

    rows = []
    for meas, stage, ms in ([("pipeline", s, pipe_ms[s]) for s in STAGES]
                            + [("api", s, api_ms[s]) for s in ("http_total", "overhead")]):
        st = summarize(ms)
        rows.append({"measurement": meas, "stage": stage, "n_requests": st["n"],
                     "n_warmup": len(warm), **{f"{s}_ms": round(st[s], 3) for s in STATS}})
    api_p95 = next(r["p95_ms"] for r in rows if r["stage"] == "http_total")
    v = verdict(api_p95)
    rows = [{**r, "verdict_api_p95": v, **info} for r in rows]
    write_csv(Path(a.csv), rows)
    plot(Path(a.fig), rows)

    print("\nMachine (thread settings left at their defaults):")
    for key, val in info.items():
        print(f"  {key:<15}{val}")
    print(f"\nRequests: {len(users)} measured users per measurement, k = {k}, one at a time; "
          f"{len(warm)} warm-up requests (other users) before each measurement, not counted. "
          f"No request was removed.\n")
    print(_table(rows))
    print(f"\nCriterion 3: {v} (API p95 = {api_p95:.2f} ms over HTTP, limit < {LIMIT_MS:.0f} ms)")
    stage_p95 = {r["stage"]: r["p95_ms"] for r in rows
                 if r["stage"] in ("retrieval", "rank", "rerank", "overhead")}
    slowest = max(stage_p95, key=stage_p95.get)
    if v == "FAIL":
        print(f"Slowest part by p95: {slowest} ({stage_p95[slowest]:.2f} ms). "
              f"Cheapest fix (NOT implemented): {FIXES[slowest]}")
    print(HONEST)
    print(f"\nWrote {a.csv} and {a.fig}")

    by = {r["stage"]: r for r in rows}
    note = (f"## Day 9c: latency benchmark (local CPU, {info['date_utc']} UTC)\n"
            f"- {len(users)} random known users (seed {seed}), k = {k}, one request at a time, "
            f"{len(warm)} warm-up requests not counted; {info['cpu']}, {info['ram']} RAM, "
            f"{info['os']}, catalog {info['catalog_size']:,} items, default threads.\n"
            f"- Pipeline p50 / p95 ms: retrieval {by['retrieval']['p50_ms']:.1f} / "
            f"{by['retrieval']['p95_ms']:.1f}, rank {by['rank']['p50_ms']:.1f} / "
            f"{by['rank']['p95_ms']:.1f}, rerank {by['rerank']['p50_ms']:.1f} / "
            f"{by['rerank']['p95_ms']:.1f}, total {by['total']['p50_ms']:.1f} / "
            f"{by['total']['p95_ms']:.1f}.\n"
            f"- API over HTTP (client time): p50 {by['http_total']['p50_ms']:.1f}, p95 "
            f"{api_p95:.1f}, p99 {by['http_total']['p99_ms']:.1f}, max "
            f"{by['http_total']['max_ms']:.1f} ms; HTTP + JSON overhead p50 "
            f"{by['overhead']['p50_ms']:.1f} ms. **Criterion 3 {v}** (p95 < 50 ms). "
            f"Slowest part by p95: {slowest}.\n"
            f"- Not a load test: one user at a time, local machine, no network delay.\n")
    print("\n--- paste into reports/notes.md ---\n" + note + "--- end ---")
    return {"rows": rows, "verdict": v, "api_p95": api_p95, "proc": proc, "note": note}


if __name__ == "__main__":
    main()
