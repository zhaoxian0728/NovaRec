"""Run the Popularity baseline on the validation window and print per-slice numbers.

Usage:  python scripts/retrieval/run_popularity.py [--interim data/interim] [--artifacts artifacts]
Needs data/interim/{interactions,items}.parquet, artifacts/cutoffs.json,
artifacts/features/item_index.json and artifacts/features/T1/ (run run_split.py and
run_features.py first). Fails clearly if only data/interim/sample/ exists.

Validation window only: retriever cutoff C = T1, validation catalog. The test window is
not run here (CLAUDE.md rule 4: test is run once, at the end).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from novarec.config import load_config
from novarec.data import eda, split
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import evaluate
from novarec.models.popularity import Popularity, load_cutoffs, load_item_index

# eval window name (split.eval_windows) -> retriever cutoff / feature folder
WINDOWS = {"validation": "T1"}
SLICE_ORDER = ("all", "cold", "longtail", "warm", "no_positive_history")


def run_window(inter, items, cutoffs, item_index, name, cfg, features_dir,
               model_cls=Popularity) -> dict:
    """Fit, recommend, evaluate and compute beyond-accuracy numbers for one window."""
    prep = prepare_window(inter, items, item_index, cutoffs, name, cfg)
    return fit_and_score(model_cls, inter, items, cutoffs, item_index, prep, cfg, features_dir)


def fit_and_score(model_cls, inter, items, cutoffs, item_index, prep, cfg, features_dir) -> dict:
    """Fit a model without training settings (Popularity, ContentKNN) and score the window."""
    model = model_cls().fit(inter, items, cutoffs=cutoffs, window=prep["cut_name"],
                            item_index=item_index, seed=cfg["seed"], features_dir=features_dir)
    return score_window(model, prep, cfg, features_dir)


def prepare_window(inter, items, item_index, cutoffs, name, cfg, cut_name=None) -> dict:
    """Everything a window needs that does not depend on the model: users, targets, seen, slices.

    name: a split.eval_windows key. cut_name: retriever cutoff (default WINDOWS[name]); e.g.
    name="ranker_A", cut_name="T0" for the ranker's T0 window.
    """
    cut_name = cut_name or WINDOWS[name]
    C, lo, hi = split.eval_windows(cutoffs)[name]
    # Targets: positives in [lo, hi) from users with a positive before C, on items with metadata.
    lt = cfg["split"]["longtail_max_train_interactions"]
    tg, _ = split.eval_targets(inter, items, C, lo, hi, lt)
    tg = tg.assign(idx=tg["item_id"].map(item_index))
    by_user = tg.groupby("user_id")["idx"].agg(set)
    sl = split.item_slices(items, inter, C, lt)
    slice_of_item = {item_index[i]: s for i, s in sl.items() if i in item_index}
    cold_mask = np.zeros(len(item_index), dtype=bool)
    for i, s in slice_of_item.items():
        cold_mask[i] = s == "cold"
    return {"name": name, "cut_name": cut_name, "cutoff": C,
            "user_ids": list(by_user.index), "targets": list(by_user.to_numpy()),
            "seen": split.seen_items(inter, C), "slice_of_item": slice_of_item,
            "cold_mask": cold_mask}


def score_window(model, prep, cfg, features_dir) -> dict:
    """Recommend for the window's users, evaluate, and compute beyond-accuracy numbers."""
    recs = model.recommend(prep["user_ids"], cfg["eval"]["k_retrieval"], prep["seen"])
    res = evaluate(recs, prep["targets"], prep["slice_of_item"], cfg, user_ids=prep["user_ids"])
    extra = beyond_accuracy(recs, prep["cut_name"], prep["cold_mask"], model.n_catalog,
                            k=cfg["eval"]["k_rank"], features_dir=features_dir)
    return {"name": prep["name"], "cutoff": prep["cutoff"], "res": res, "beyond": extra,
            "n_catalog": model.n_catalog}


def slice_table(res) -> pd.DataFrame:
    """One row per slice: n_users, the three metrics, unstable flag."""
    t = res.table.pivot(index="slice", columns="metric", values="mean")
    unstable = res.table.groupby("slice")["unstable"].any()
    t.insert(0, "n_users", pd.Series(res.n_users))
    t["unstable"] = unstable
    order = [s for s in SLICE_ORDER if s in t.index]
    return t.loc[order, ["n_users", "Recall@100", "Recall@10", "NDCG@10", "unstable"]]


def notes_text(results: list[dict]) -> str:
    lines = ["## Day 3d: Popularity baseline, real numbers (full data)"]
    for r in results:
        t, b = slice_table(r["res"]), r["beyond"]
        a, c = t.loc["all"], t.loc["cold"]
        flag = " (cold UNSTABLE)" if c["unstable"] else ""
        lines.append(
            f"- {r['name']} (C={eda.to_date(r['cutoff'])}, catalog {r['n_catalog']:,}): "
            f"all n={int(a['n_users']):,} R@100={a['Recall@100']:.4f} R@10={a['Recall@10']:.4f} "
            f"NDCG@10={a['NDCG@10']:.4f}; cold n={int(c['n_users']):,} "
            f"R@100={c['Recall@100']:.4f}{flag}.")
        lines.append(
            f"  top-10: diversity {b['diversity']:.3f}, distinct leaf cats {b['distinct_leaf']:.2f}, "
            f"cold share {b['cold_share']:.3f}, coverage {b['coverage']:.5f}.")
        lt, w = t.loc["longtail"], t.loc["warm"]
        lines.append(
            f"  longtail n={int(lt['n_users']):,} R@100={lt['Recall@100']:.4f}; "
            f"warm n={int(w['n_users']):,} R@100={w['Recall@100']:.4f}. "
            f"Validation only; the test window is not run.")
    return "\n".join(lines) + "\n"


def run(interim: str, artifacts: str, notes: str = "reports/notes.md",
        cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    inter, items = eda.load_full_outputs(interim)        # raises on sample-only data
    cutoffs = load_cutoffs(f"{artifacts}/cutoffs.json")
    item_index = load_item_index(f"{artifacts}/features/item_index.json")
    results = []
    for name in WINDOWS:
        r = run_window(inter, items, cutoffs, item_index, name, cfg, f"{artifacts}/features")
        print(f"\n=== Popularity, {name} window (C = {eda.to_date(r['cutoff'])}, "
              f"catalog {r['n_catalog']:,} items) ===")
        print(slice_table(r["res"]).to_string(float_format=lambda x: f"{x:.4f}"))
        print("top-10 beyond accuracy: " + ", ".join(f"{k}={v:.4f}" for k, v in r["beyond"].items()))
        results.append(r)
    eda.append_notes(notes_text(results), notes)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--notes", default="reports/notes.md")
    a = ap.parse_args()
    run(a.interim, a.artifacts, a.notes)
