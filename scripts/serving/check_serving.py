"""Day 9a: replay the 200 parity users through the live pipeline and compare with stage C.

Usage:  python scripts/serving/check_serving.py [--serving artifacts/serving]
Runs on Colab right after the export and again on the laptop after unzipping the bundle.

PASS if at least 198 of 200 users get exactly the frozen top 10 in the same order. Tiny float
differences (GPU vs CPU, xgboost/numpy builds) can swap two near-tied items, so 2 users may differ.
Otherwise it prints the first 3 differences and stops with an error.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from novarec.serve.pipeline import Pipeline

MAX_DIFF = 2      # users allowed to differ (198 of 200 must match)
SHOW = 3          # differences printed on failure


def run_check(serving_dir="artifacts/serving", max_diff: int = MAX_DIFF) -> dict:
    pipe = Pipeline(serving_dir)
    parity = json.loads((Path(serving_dir) / "parity.json").read_text())
    made_with = pipe.settings.get("versions", {}).get("xgboost", "?")
    if made_with.split(".")[0] != xgb.__version__.split(".")[0]:
        print(f"WARNING: the bundle was made with xgboost {made_with}, this machine has "
              f"{xgb.__version__}. Scores may differ slightly.")
    n_match, diffs, total_ms = 0, [], []
    for u, frozen in zip(parity["users"], parity["top10"]):
        try:
            res = pipe.recommend(u, k=int(parity["k"]))
            live = [it["item_id"] for it in res["items"]]
            total_ms.append(res["timings_ms"]["total"])
        except Exception as e:   # noqa: BLE001 - report any failure as a difference
            live = [f"ERROR: {e}"]
        if live == frozen:
            n_match += 1
        else:
            first = next((j for j, (a, b) in enumerate(zip(live, frozen)) if a != b),
                         min(len(live), len(frozen)))
            diffs.append({"user_id": u, "frozen": frozen, "live": live, "first_slot": first + 1})
    n = len(parity["users"])
    ok = n_match >= n - max_diff
    print(f"Parity: {n_match} of {n} users match the frozen stage C top {parity['k']} exactly, "
          f"in the same order (need at least {n - max_diff}): {'PASS' if ok else 'FAIL'}")
    if total_ms:
        print(f"Request time (total): median {np.median(total_ms):.1f} ms, "
              f"95th percentile {np.percentile(total_ms, 95):.1f} ms (information only).")
    return {"ok": ok, "n_match": n_match, "n": n, "diffs": diffs}


def main(serving_dir: str) -> None:
    r = run_check(serving_dir)
    if not r["ok"]:
        for d in r["diffs"][:SHOW]:
            print(f"\nuser {d['user_id']} (first difference at slot {d['first_slot']}):\n"
                  f"  frozen: {d['frozen']}\n  live:   {d['live']}")
        raise SystemExit("STOP: the live pipeline does not reproduce the frozen stage C lists.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serving", default="artifacts/serving")
    main(ap.parse_args().serving)
