"""Train MF+BPR on the VALIDATION window and compare it with Popularity and ContentKNN.

Usage:  python scripts/retrieval/run_mf_bpr.py [--resume] [--config configs/dev_small.yaml]
                                     [--interim data/interim] [--artifacts artifacts]
Trains on positives before C = T1 (GPU if available), early-stops on Recall@100 of a fixed
random subset of validation users, saves artifacts/mf_last.pt (every epoch) and artifacts/mf.pt
(best), then evaluates all validation users and saves reports/val_mf_bpr.csv.

Validation window only. There is deliberately no option for the test window (CLAUDE.md rule 4).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import load_config
from novarec.data import eda
from novarec.eval.evaluate import evaluate
from novarec.models.content_knn import ContentKNN
from novarec.models.mf_bpr import MFBPR
from novarec.models.popularity import Popularity, load_cutoffs, load_item_index
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_popularity as rp

EARLY_STOP_USERS = 10_000      # size of the fixed validation subset used after each epoch
EARLY_STOP_BOOTSTRAP = 10      # the mean is exact; CIs are not needed for early stopping


def make_eval_fn(prep: dict, cfg: dict):
    """Recall@100 (all slice) on a FIXED seeded subset of validation users, same every epoch."""
    n = len(prep["user_ids"])
    pick = np.sort(np.random.default_rng(cfg["seed"]).choice(n, min(EARLY_STOP_USERS, n),
                                                              replace=False))
    users = [prep["user_ids"][j] for j in pick]
    targets = [prep["targets"][j] for j in pick]
    quick = dict(cfg, eval=dict(cfg["eval"], bootstrap_samples=EARLY_STOP_BOOTSTRAP))
    k = cfg["eval"]["k_retrieval"]

    def eval_fn(model) -> float:
        res = evaluate(model.recommend(users, k, prep["seen"]), targets, prep["slice_of_item"],
                       quick)
        t = res.table
        return float(t[(t["slice"] == "all") & (t["metric"] == f"Recall@{k}")]["mean"].iloc[0])

    print(f"Early stopping on a fixed subset of {len(users):,} of {n:,} validation users.")
    return eval_fn


def load_inputs(interim: str, artifacts: str):
    """Full-run data (fails clearly on sample-only data), cutoffs, item index, features dir."""
    inter, items = eda.load_full_outputs(interim)
    cutoffs = load_cutoffs(f"{artifacts}/cutoffs.json")
    item_index = load_item_index(f"{artifacts}/features/item_index.json")
    return inter, items, cutoffs, item_index, f"{artifacts}/features"


def validation_prep(inter, items, item_index, cutoffs, cfg) -> dict:
    (name,) = rp.WINDOWS                                  # validation only
    return rp.prepare_window(inter, items, item_index, cutoffs, name, cfg)


def baseline_results(inter, items, cutoffs, item_index, prep, cfg, feats) -> dict:
    """Popularity and ContentKNN scored on the same users as the trained model."""
    return {m: rp.fit_and_score(cls, inter, items, cutoffs, item_index, prep, cfg, feats)
            for m, cls in {"Popularity": Popularity, "ContentKNN": ContentKNN}.items()}


def run(interim: str, artifacts: str, out_csv: str = "reports/val_mf_bpr.csv",
        cfg: dict | None = None, resume: bool = False) -> dict:
    cfg = cfg or load_config()
    inter, items, cutoffs, item_index, feats = load_inputs(interim, artifacts)
    prep = validation_prep(inter, items, item_index, cutoffs, cfg)

    mf = MFBPR().fit(inter, items, cutoffs=cutoffs, window=prep["cut_name"],
                     item_index=item_index, params=cfg["models"]["mf_bpr"], seed=cfg["seed"],
                     eval_fn=make_eval_fn(prep, cfg), ckpt_dir=artifacts, resume=resume)

    results = baseline_results(inter, items, cutoffs, item_index, prep, cfg, feats)
    results["MFBPR"] = rp.score_window(mf, prep, cfg, feats)

    rb.report(results, [("MFBPR", "ContentKNN"), ("MFBPR", "Popularity")], out_csv)
    print(f"\nMF+BPR: {len(mf.history)} epochs run, best epoch "
          f"{mf.best_epoch + 1} (subset Recall@100 {mf.best_score:.4f}). "
          f"{mf.n_untrained:,} of {mf.n_catalog:,} catalog items untrained.")
    print("Note: cold recall near 0 is EXPECTED for MF+BPR (cold items have no learned vector).")
    print(f"Checkpoints: {Path(artifacts) / 'mf.pt'} (best), {Path(artifacts) / 'mf_last.pt'} (last).")
    return {"results": results, "model": mf}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--config", default=None, help="override file, e.g. configs/dev_small.yaml")
    ap.add_argument("--out", default="reports/val_mf_bpr.csv")
    ap.add_argument("--resume", action="store_true", help="continue from artifacts/mf_last.pt")
    a = ap.parse_args()
    run(a.interim, a.artifacts, a.out, load_config(a.config), a.resume)
