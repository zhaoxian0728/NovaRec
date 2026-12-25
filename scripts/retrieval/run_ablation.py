"""Two-Tower ablation on the VALIDATION window: change one part at a time, keep the rest equal.

Usage:  python scripts/retrieval/run_ablation.py [--resume] [--variants id_only,content_only]
                                       [--config configs/dev_small.yaml]
                                       [--interim data/interim] [--artifacts artifacts]
Variants (everything not listed comes from configs/default.yaml, same seed, same early stopping
on the same fixed subset of validation users as run_two_tower.py):
- id_only:       ID embeddings only, no content. id_dropout = 0: dropout swaps an item's ID for
                 the shared "unknown" vector so the model learns to lean on content; with no
                 content that is meaningless. So id_only differs from the hybrid in 2 settings.
- content_only:  content + category only, no IDs. id_dropout does not apply (no IDs to drop).
- hybrid_p03:    both on, id_dropout 0.3, logQ on. The REFERENCE: loaded from the Day 5a
                 checkpoint artifacts/two_tower_T1.pt (read only, never retrained or written).
- hybrid_p05:    both on, id_dropout 0.5, logQ on.
- hybrid_nologq: both on, id_dropout 0.3, logQ off.
Checkpoints: artifacts/ablation/{variant}/two_tower_T1[_last].pt. A finished variant is skipped
(its best checkpoint is loaded); --resume continues an interrupted one from its _last.pt.
Outputs: reports/val_ablation.csv, reports/figures/val_ablation.png.
Validation window only. There is deliberately no option for the test window (CLAUDE.md rule 4).
"""
from __future__ import annotations

import argparse
import gc
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import load_config
from novarec.models.two_tower import TwoTower
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp

REFERENCE = "hybrid_p03"
VARIANTS = {
    "id_only":       {"use_id": True, "use_content": False, "id_dropout": 0.0, "logq": True},
    # id_dropout is unused here: there are no ID embeddings to drop.
    "content_only":  {"use_id": False, "use_content": True, "id_dropout": 0.3, "logq": True},
    "hybrid_p03":    {"use_id": True, "use_content": True, "id_dropout": 0.3, "logq": True},
    "hybrid_p05":    {"use_id": True, "use_content": True, "id_dropout": 0.5, "logq": True},
    "hybrid_nologq": {"use_id": True, "use_content": True, "id_dropout": 0.3, "logq": False},
}
CKPT = "two_tower_T1"                       # file name inside each variant's folder
# Colorblind-safe palette in a fixed order (adjacent bars stay distinguishable for common
# colour-vision deficiencies); one colour per variant.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def _read(path: Path):
    """Checkpoint dict, or None if missing or unreadable (half-written after a disconnect)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
        return None


def _ended(st, epochs: int) -> bool:
    return bool(st["done"]) or st["epoch"] + 1 >= epochs


def is_finished(folder: Path, epochs: int) -> bool:
    """True if training ended (early stop or epoch limit) and the best checkpoint is whole."""
    last, best = _read(folder / f"{CKPT}_last.pt"), _read(folder / f"{CKPT}.pt")
    return (last is not None and best is not None and _ended(last, epochs)
            and best["epoch"] == last["best_epoch"])


def fit_variant(name, inter, items, cutoffs, item_index, feats, cfg, artifacts, eval_fn,
                resume) -> TwoTower:
    params = dict(cfg["models"]["two_tower"], **VARIANTS[name])
    common = {"cutoffs": cutoffs, "window": rp.WINDOWS["validation"], "item_index": item_index,
              "params": params, "seed": cfg["seed"], "features_dir": feats}
    if name == REFERENCE:
        main = Path(artifacts) / f"{CKPT}.pt"
        if not main.exists():
            raise FileNotFoundError(f"{main} not found. Run scripts/retrieval/run_two_tower.py first "
                                    f"(Day 5a); the ablation reuses it as {REFERENCE}.")
        print(f"\n--- {name}: loading the Day 5a checkpoint {main} (not retrained) ---")
        return TwoTower().fit(inter, items, ckpt_dir=artifacts, from_checkpoint=True, **common)
    folder = Path(artifacts) / "ablation" / name
    if is_finished(folder, params["epochs"]):
        print(f"\n--- {name}: skipping, already finished ({folder}) ---")
        return TwoTower().fit(inter, items, ckpt_dir=folder, from_checkpoint=True, **common)
    last_path = folder / f"{CKPT}_last.pt"
    if resume and last_path.exists():
        last = _read(last_path)
        if last is None or _ended(last, params["epochs"]):    # damaged files: nothing to resume
            print(f"{name}: checkpoint files are damaged; training again from scratch.")
            resume = False
    print(f"\n--- {name}: training, checkpoints in {folder} ---")
    return TwoTower().fit(inter, items, ckpt_dir=folder, eval_fn=eval_fn, resume=resume,
                          **common)


def plot(table, best_epoch: dict, fig_path: str):
    """Grouped bars: Recall@100 per slice, one bar per variant, 95% CI error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slices = [s for s in rp.SLICE_ORDER if s in set(table["slice"])]
    variants = list(dict.fromkeys(table["model"]))
    width = 0.8 / len(variants)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    for j, v in enumerate(variants):
        t = table[table["model"] == v].set_index("slice").reindex(slices)
        y = t["Recall@100"].to_numpy()
        err = [y - t["Recall@100_lo"].to_numpy(), t["Recall@100_hi"].to_numpy() - y]
        ax.bar(np.arange(len(slices)) + (j - (len(variants) - 1) / 2) * width, y, width,
               yerr=err, color=COLORS[j % len(COLORS)], edgecolor="white", linewidth=2,
               capsize=3, ecolor="#191919", error_kw={"elinewidth": 1},
               label=f"{v} (best epoch {best_epoch[v] + 1})")
    n = table.drop_duplicates("slice").set_index("slice")["n_users"]
    ax.set_xticks(np.arange(len(slices)),
                  [f"{s}\n(n={int(n[s]):,} users)" for s in slices], color="#191919")
    ax.set_xlabel("Item slice of the user's validation targets", color="#666666")
    ax.set_ylabel("Recall@100 (mean, 95% CI)", color="#666666")
    ax.set_title("Two-Tower ablation, validation window", color="#191919")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved {fig_path}")


def run(interim: str, artifacts: str, out_csv: str = "reports/val_ablation.csv",
        fig: str = "reports/figures/val_ablation.png", cfg: dict | None = None,
        resume: bool = False, variants=None) -> dict:
    cfg = cfg or load_config()
    variants = list(variants or VARIANTS)
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants {sorted(unknown)}; choose from {list(VARIANTS)}")
    if REFERENCE not in variants:
        variants.append(REFERENCE)            # needed for the paired differences; no training
    variants = [v for v in VARIANTS if v in variants]

    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    prep = rm.validation_prep(inter, items, item_index, cutoffs, cfg)
    eval_fn = rm.make_eval_fn(prep, cfg)
    results, best_epoch = {}, {}
    for v in variants:
        model = fit_variant(v, inter, items, cutoffs, item_index, feats, cfg, artifacts,
                            eval_fn, resume)
        best_epoch[v] = int(model.best_epoch)
        results[v] = rp.score_window(model, prep, cfg, feats)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pairs = [(v, REFERENCE) for v in variants if v != REFERENCE]
    table = rb.report(results, pairs, out_csv, diff_metrics=("Recall@100", "NDCG@10"))
    table.insert(1, "best_epoch", table["model"].map(lambda v: best_epoch[v] + 1))
    table.to_csv(out_csv, index=False)
    print("\nBest epoch (1-based) per variant: "
          + ", ".join(f"{v} {best_epoch[v] + 1}" for v in variants))
    plot(table, best_epoch, fig)
    return {"results": results, "table": table, "best_epoch": best_epoch}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Two-Tower ablation (validation window only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--config", default=None, help="override file, e.g. configs/dev_small.yaml")
    ap.add_argument("--out", default="reports/val_ablation.csv")
    ap.add_argument("--fig", default="reports/figures/val_ablation.png")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted variant from its _last.pt")
    ap.add_argument("--variants", default=None,
                    help=f"comma-separated subset of {','.join(VARIANTS)} "
                         f"({REFERENCE} is always loaded as the reference)")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.out, a.fig, load_config(a.config), a.resume,
        a.variants.split(",") if a.variants else None)
