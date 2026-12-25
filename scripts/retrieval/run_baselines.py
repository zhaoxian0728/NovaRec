"""Compare Popularity and ContentKNN on the VALIDATION window and print one table.

Usage:  python scripts/retrieval/run_baselines.py [--interim data/interim] [--artifacts artifacts]
Needs the same inputs as run_popularity.py (full data; fails clearly on sample-only data).

Validation window only: retriever cutoff C = T1, validation catalog. There is deliberately no
option for the test window (CLAUDE.md rule 4: test is run once, at the end).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import load_config
from novarec.data import eda
from novarec.eval.evaluate import compare
from novarec.models.content_knn import ContentKNN
from novarec.models.popularity import Popularity, load_cutoffs, load_item_index
from scripts.retrieval import run_popularity as rp

MODELS = {"Popularity": Popularity, "ContentKNN": ContentKNN}
METRICS = ("Recall@100", "Recall@10", "NDCG@10")


def results_table(results: dict) -> pd.DataFrame:
    """Numeric table: one row per (model, slice) with mean and 95% CI for each metric."""
    rows = []
    for model, r in results.items():
        res = r["res"]
        slices = [s for s in rp.SLICE_ORDER if s in res.n_users]
        for s in slices:
            row = {"model": model, "slice": s, "n_users": res.n_users[s]}
            for m in METRICS:
                t = res.table[(res.table["slice"] == s) & (res.table["metric"] == m)].iloc[0]
                row.update({f"{m}": t["mean"], f"{m}_lo": t["ci_lo"], f"{m}_hi": t["ci_hi"]})
                row["unstable"] = bool(t["unstable"])
            rows.append(row)
    return pd.DataFrame(rows)


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["model", "slice", "n_users"]].copy()
    for m in METRICS:
        out[m] = [f"{a:.4f} [{lo:.4f}, {hi:.4f}]"
                  for a, lo, hi in zip(df[m], df[f"{m}_lo"], df[f"{m}_hi"])]
    out["unstable"] = df["unstable"]
    return out


def report(results: dict, pairs, out_csv: str, diff_metrics=None) -> pd.DataFrame:
    """Print the table (mean [95% CI]), paired differences A minus B for each (A, B) in pairs
    (only diff_metrics if given), and top-10 beyond-accuracy numbers; save the numeric table to
    out_csv and return it."""
    table = results_table(results)
    first = next(iter(results.values()))
    print(f"\n=== Validation window (C = {eda.to_date(first['cutoff'])}), mean [95% CI] ===")
    print(pretty(table).to_string(index=False))

    for a, b in pairs:
        diff = compare(results[a]["res"], results[b]["res"])
        if diff_metrics:
            diff = diff[diff["metric"].isin(diff_metrics)]
        print(f"\n=== Paired difference, {a} minus {b} (mean_diff [95% CI]) ===")
        d = diff[["slice", "metric", "n_users"]].copy()
        d["diff"] = [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                     for m, lo, hi in zip(diff["mean_diff"], diff["ci_lo"], diff["ci_hi"])]
        print(d.to_string(index=False))

    print("\n=== Top-10 beyond accuracy ===")
    print(pd.DataFrame({m: r["beyond"] for m, r in results.items()}).T
          .to_string(float_format=lambda x: f"{x:.5f}"))

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    return table


def run(interim: str, artifacts: str, out_csv: str = "reports/val_baselines.csv",
        cfg: dict | None = None, expect_pop_r100: float | None = 0.0279) -> dict:
    cfg = cfg or load_config()
    inter, items = eda.load_full_outputs(interim)        # raises on sample-only data
    cutoffs = load_cutoffs(f"{artifacts}/cutoffs.json")
    item_index = load_item_index(f"{artifacts}/features/item_index.json")
    feats = f"{artifacts}/features"
    (name,) = rp.WINDOWS                                  # validation only
    results = {m: rp.run_window(inter, items, cutoffs, item_index, name, cfg, feats, cls)
               for m, cls in MODELS.items()}

    table = report(results, [("ContentKNN", "Popularity")], out_csv)   # saved before the checks

    def val(model, s):
        return table[(table["model"] == model) & (table["slice"] == s)]["Recall@100"].iloc[0]

    pop_cold, knn_cold = val("Popularity", "cold"), val("ContentKNN", "cold")
    print("\nSanity checks:")
    print(f"  Popularity cold Recall@100 == 0: {'PASS' if pop_cold == 0 else 'FAIL'} ({pop_cold:.4f})")
    if expect_pop_r100 is not None:
        got = val("Popularity", "all")
        ok = round(got, 4) == round(expect_pop_r100, 4)
        print(f"  Popularity all Recall@100 matches earlier run ({expect_pop_r100}): "
              f"{'PASS' if ok else 'FAIL'} ({got:.4f})")
    print(f"  ContentKNN cold Recall@100 > 0: {'PASS' if knn_cold > 0 else 'FAIL'} ({knn_cold:.4f})")
    if not knn_cold > 0:
        print("STOP: ContentKNN cold recall is 0. Cold items are not being recommended; "
              "tell the project owner before going on.")
        raise SystemExit(1)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="reports/val_baselines.csv")
    a = ap.parse_args()
    run(a.interim, a.artifacts, a.out)
