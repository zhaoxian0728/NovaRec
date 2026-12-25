"""Build item content features for T0, T1, T2 and print a plain-words report (Colab CPU).

Usage:  python scripts/data/run_features.py [--interim data/interim] [--artifacts artifacts]
Needs data/interim/items.parquet and artifacts/cutoffs.json (run scripts/data/run_split.py first).
Fails clearly if only data/interim/sample/ exists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from novarec.config import load_config
from novarec.data import eda, features


def load_inputs(interim: str, artifacts: str):
    items_p, cut_p = Path(interim) / "items.parquet", Path(artifacts) / "cutoffs.json"
    if not items_p.exists():
        sample = (Path(interim) / "sample" / "items.parquet").exists()
        raise FileNotFoundError(
            f"Full items file not found: {items_p}. "
            + ("Only data/interim/sample/ exists here, and it must not be used. " if sample else "")
            + "Run on Colab with Google Drive mounted so data/ points to your Drive copy.")
    if not cut_p.exists():
        raise FileNotFoundError(f"{cut_p} not found. Run scripts/data/run_split.py first.")
    return pd.read_parquet(items_p), json.loads(cut_p.read_text())


def spot_check(res: dict, n: int = 5, k: int = 3, seed: int = 0) -> None:
    """Print n random cold items (first_ts >= cutoff) with their k nearest items by title."""
    z, titles = res["content"], res["titles"]
    cold = np.where((res["first_ts"] >= res["cutoff"]) & ~res["empty_text"])[0]
    rng = np.random.default_rng(seed)
    for i in rng.choice(cold, size=min(n, len(cold)), replace=False):
        sims = z @ z[i]
        sims[i] = -np.inf
        print(f"  cold: {titles[i][:70]}")
        for j in np.argsort(-sims)[:k]:
            print(f"      near ({sims[j]:.2f}): {titles[j][:70]}")


def run(interim: str, artifacts: str, notes: str = "reports/notes.md") -> None:
    cfg = load_config()
    items, cut = load_inputs(interim, artifacts)
    res = features.build_all_windows(items, cut, cfg, f"{artifacts}/features")
    lines = []
    for w, r in res.items():
        s, cold = r["stats"], r["first_ts"] >= r["cutoff"]
        nz = (np.linalg.norm(r["content"], axis=1) > 0)
        cold_share = float(nz[cold].mean()) if cold.any() else float("nan")
        print(f"\n=== {w} (cutoff {eda.to_date(r['cutoff'])}) ===")
        print(f"  items used to fit (first review before cutoff): {s['n_fit']:,}")
        print(f"  words/phrases in the TF-IDF vocabulary: {s['vocab_size']:,}")
        print(f"  share of variance the {cfg['features']['svd_dim']} numbers keep: "
              f"{s['explained_variance']:.1%}")
        print(f"  items with empty text (zero vector): {s['n_empty_text']:,}")
        print(f"  cold items: {int(cold.sum()):,}; share with a non-zero vector: {cold_share:.1%}")
        print("  spot check (5 cold items and their 3 nearest neighbours):")
        spot_check(r)
        lines.append(f"{w}: fit {s['n_fit']:,} items, vocab {s['vocab_size']:,}, variance kept "
                     f"{s['explained_variance']:.1%}, empty text {s['n_empty_text']:,}, "
                     f"cold with vector {cold_share:.1%}.")
    eda.append_notes("## Day 2b: item features (full run)\n"
                     "- TF-IDF+SVD and category vocab refit per cutoff on items with global "
                     "first_ts < cutoff; saved to artifacts/features/{T0,T1,T2}.\n"
                     + "".join(f"- {line}\n" for line in lines), notes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--notes", default="reports/notes.md")
    a = ap.parse_args()
    run(a.interim, a.artifacts, a.notes)
