"""Train the hybrid Two-Tower and compare it with Popularity, ContentKNN and MF+BPR (validation).

Usage:  python scripts/retrieval/run_two_tower.py [--resume] [--config configs/dev_small.yaml]
                                        [--window T1] [--interim data/interim] [--artifacts artifacts]
--window T1 (default): train on positives before T1 with early stopping on a fixed subset of
validation users, then evaluate all validation users and save reports/val_two_tower.csv.
MF+BPR is not retrained: its best checkpoint artifacts/mf.pt (from run_mf_bpr.py) is loaded.
--window T0 / T2: train only (all epochs, no early stopping) and save two_tower_{window}.pt for
later days. Evaluation runs only for T1. The test window is never evaluated here (CLAUDE.md rule 4).
Checkpoints: artifacts/two_tower_{window}_last.pt (every epoch), two_tower_{window}.pt (best).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import load_config
from novarec.models.mf_bpr import MFBPR
from novarec.models.two_tower import TwoTower
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp


def run(interim: str, artifacts: str, out_csv: str = "reports/val_two_tower.csv",
        cfg: dict | None = None, resume: bool = False, window: str = "T1") -> dict:
    cfg = cfg or load_config()
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    common = {"cutoffs": cutoffs, "window": window, "item_index": item_index,
              "params": cfg["models"]["two_tower"], "seed": cfg["seed"], "ckpt_dir": artifacts,
              "resume": resume, "features_dir": feats}

    if window != rp.WINDOWS["validation"]:
        tt = TwoTower().fit(inter, items, **common)
        print(f"\nTrained Two-Tower for {window} ({len(tt.history)} epochs, no early stopping): "
              f"{Path(artifacts) / f'two_tower_{window}.pt'}. Evaluation runs only for T1 "
              f"(validation).")
        return {"results": {}, "model": tt}

    mf_path = Path(artifacts) / "mf.pt"
    if not mf_path.exists():
        raise FileNotFoundError(f"{mf_path} not found. Run scripts/retrieval/run_mf_bpr.py first "
                                f"(Day 4); this script reuses its best checkpoint.")
    prep = rm.validation_prep(inter, items, item_index, cutoffs, cfg)
    tt = TwoTower().fit(inter, items, eval_fn=rm.make_eval_fn(prep, cfg), **common)

    mf = MFBPR().fit(inter, items, cutoffs=cutoffs, window=window, item_index=item_index,
                     params=cfg["models"]["mf_bpr"], seed=cfg["seed"], ckpt_dir=artifacts,
                     from_checkpoint=True)
    results = rm.baseline_results(inter, items, cutoffs, item_index, prep, cfg, feats)
    results["MFBPR"] = rp.score_window(mf, prep, cfg, feats)
    results["TwoTower"] = rp.score_window(tt, prep, cfg, feats)

    rb.report(results, [("TwoTower", "MFBPR"), ("TwoTower", "ContentKNN")], out_csv)
    print(f"\nTwo-Tower: {len(tt.history)} epochs run, best epoch {tt.best_epoch + 1} "
          f"(subset Recall@100 {tt.best_score:.4f}). {tt.n_untrained:,} of {tt.n_catalog:,} "
          f"catalog items untrained (scored through content + e_UNK).")
    print(f"Checkpoints: {Path(artifacts) / 'two_tower_T1.pt'} (best), "
          f"{Path(artifacts) / 'two_tower_T1_last.pt'} (last).")
    return {"results": results, "model": tt}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--config", default=None, help="override file, e.g. configs/dev_small.yaml")
    ap.add_argument("--out", default="reports/val_two_tower.csv")
    ap.add_argument("--resume", action="store_true",
                    help="continue from artifacts/two_tower_{window}_last.pt")
    ap.add_argument("--window", default="T1", choices=["T0", "T1", "T2"],
                    help="retriever cutoff; only T1 is evaluated (validation)")
    a = ap.parse_args()
    run(a.interim, a.artifacts, a.out, load_config(a.config), a.resume, a.window)
