"""The three final Two-Tower copies (T0, T1, T2) and the ranker candidates for T0 and T1.

Usage:  python scripts/retrieval/train_windows.py [--resume] [--interim data/interim] [--artifacts artifacts]
Always reads configs/final.yaml (the tuning pick) merged on top of configs/default.yaml.

Models, all with the same settings, in artifacts/final/:
- T1: NOT retrained. The tuning checkpoint final.t1_checkpoint is loaded, its settings and epoch
  count are checked, and it is copied to artifacts/final/two_tower_T1.pt.
- T0 (positives with ts < T0) and T2 (ts < T2): exactly final.fixed_epochs epochs, no early
  stopping (T2 has no labels we may look at before the final test; T0 follows the same recipe). Each uses its
  own window's content features. A finished window is skipped only if its settings AND its epoch
  count match final.yaml; --resume continues an interrupted one.
Candidates (top-100 per user, seen items removed, full eligible catalog, cold items included):
- artifacts/candidates_T0.parquet: T0 model, users with a target in [T0, T1) (ranker training).
- artifacts/candidates_T1.parquet: T1 model, the validation users, targets in [T1, T2).
  T2 candidates are made by final_test.py with export_candidates(); nothing here reads the test window.
Report: reports/candidate_report.csv (Recall@100 per slice with 95% CIs, users with a positive
in their top 100/200/500, cold positives found, cold share of candidates, training pairs/epochs).
"""
from __future__ import annotations

import argparse
import filecmp
import gc
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT, _merge, load_config
from novarec.eval.evaluate import evaluate
from novarec.models.content_knn import ContentKNN
from novarec.models.two_tower import TwoTower
from scripts.retrieval import run_ablation as ra
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import tune_two_tower as tt

FINAL_YAML = ROOT / "configs" / "final.yaml"
# Retriever cutoff -> evaluation window of its labels (split.eval_windows). No T2 here (final_test.py).
CAND_WINDOWS = {"T0": "ranker_A", "T1": "validation"}
INFO_K = (200, 500)              # extra list lengths, shown as information only
SLICES = ("all", "cold", "longtail", "warm")
SANITY_TOL = 1e-4                # T1 Recall@100 may differ from the tuning table by at most this
MIN_RANKER_USERS = 2000          # fewer T0 users with a positive in their 100 -> warning


# ---------------------------------------------------------------------- settings
def load_final(final_path=FINAL_YAML, base: dict | None = None) -> dict:
    """default.yaml (or `base`) with final.yaml merged on top. Clear error if it is missing."""
    p = Path(final_path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. It holds the Two-Tower settings picked by tune_two_tower.py: copy "
            f"artifacts/results/final.yaml to configs/final.yaml, commit it, then run again.")
    raw = yaml.safe_load(p.read_text()) or {}
    need = {"fixed_epochs", "t1_checkpoint"}
    if not need <= set(raw.get("final") or {}):
        raise ValueError(f"{p} must have final.fixed_epochs and final.t1_checkpoint.")
    return _merge(base or load_config(), raw)


def meta_params(params: dict) -> dict:
    """The settings a checkpoint stores (TwoTower._meta): everything but epochs/patience."""
    p = {"use_id": True, "use_content": True, **params}
    return {k: v for k, v in p.items() if k not in ("epochs", "patience")}


def window_status(folder: Path, w: str, params: dict, cutoff: float, seed: int) -> str:
    """'finished', 'partial' (same settings, fewer epochs) or 'fresh' (train from scratch)."""
    last = ra._read(folder / f"two_tower_{w}_last.pt")
    best = ra._read(folder / f"two_tower_{w}.pt")
    if last is None or "meta" not in last:
        return "fresh"
    m, epochs = last["meta"], params["epochs"]
    if (m.get("params"), m.get("cutoff"), m.get("window"), m.get("seed")) != \
            (meta_params(params), cutoff, w, seed):
        return "fresh"                                  # different settings or data window
    done = last["epoch"] + 1
    if done == epochs and len(last["history"]) == epochs and best is not None \
            and best.get("epoch") == last["epoch"]:
        return "finished"
    return "partial" if done < epochs else "fresh"      # more epochs than wanted: start again


# ---------------------------------------------------------------------- models
def load_t1(inter, items, common: dict, params: dict, art: Path, t1_checkpoint: str,
            final_dir: Path) -> TwoTower:
    """Load the tuned T1 checkpoint (settings checked, never retrained) and copy it."""
    src = art / t1_checkpoint
    if src.name != "two_tower_T1.pt":
        raise ValueError(f"final.t1_checkpoint must point to a two_tower_T1.pt file, got {src}")
    if not src.exists():
        raise FileNotFoundError(f"{src} not found (final.t1_checkpoint). Run tune_two_tower.py first.")
    print(f"\n--- T1: loading {src} (not retrained) ---")
    model = TwoTower().fit(inter, items, params=params, ckpt_dir=src.parent,
                           from_checkpoint=True, **common)       # raises if settings differ
    if model.best_epoch + 1 != params["epochs"]:
        raise ValueError(f"{src} is from epoch {model.best_epoch + 1}, but final.fixed_epochs is "
                         f"{params['epochs']}. configs/final.yaml and the checkpoint disagree.")
    dst = final_dir / src.name
    if dst.exists() and filecmp.cmp(src, dst, shallow=False):
        print(f"{dst} is already an identical copy.")
    else:
        shutil.copy2(src, dst)
        print(f"Copied to {dst}.")
    return model


def train_window(w: str, inter, items, common: dict, params: dict, folder: Path,
                 resume: bool) -> TwoTower:
    """Train T0 or T2 for exactly params['epochs'] epochs (no early stopping), or skip it."""
    status = window_status(folder, w, params, common["cutoffs"][w], common["seed"])
    args = dict(common, window=w, params=params, ckpt_dir=folder)
    if status == "finished":
        print(f"\n--- {w}: skipping, already finished ({params['epochs']} epochs, same settings) ---")
        return TwoTower().fit(inter, items, from_checkpoint=True, **args)
    go_on = resume and status == "partial"
    print(f"\n--- {w}: training {params['epochs']} epochs, no early stopping"
          f"{' (resuming)' if go_on else ''}; checkpoints in {folder} ---")
    return TwoTower().fit(inter, items, eval_fn=None, resume=go_on, **args)


# ---------------------------------------------------------------------- candidates
def export_candidates(model, knn, user_ids, seen, n: int, path, item_ids, recs=None):
    """Top-n candidates per user as a Parquet table (final_test.py reuses this for T2).

    Columns: user_id, item_id, rank (1 = best), tt_score, content_cos (float32). Seen items are
    removed by recommend(); -1 padding is dropped, so ranks run 1..m without gaps. `recs` may be
    a precomputed recommend() result with at least n columns.
    """
    user_ids = list(user_ids)
    recs = model.recommend(user_ids, n, seen) if recs is None else np.asarray(recs)
    recs = recs[:, :n]
    tt_score, cos = model.score_items(user_ids, recs), knn.score_items(user_ids, recs)
    row, col = np.nonzero(recs >= 0)                        # row-major: by user, then rank
    df = pd.DataFrame({"user_id": np.asarray(user_ids, dtype=object)[row],
                       "item_id": item_ids[recs[row, col]],
                       "rank": (col + 1).astype(np.int32),
                       "tt_score": tt_score[row, col].astype(np.float32),
                       "content_cos": cos[row, col].astype(np.float32)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"Saved {path}: {len(df):,} rows, {df['user_id'].nunique():,} users.")
    return df


def window_report(w: str, model, prep: dict, recs: np.ndarray, cfg: dict, n: int):
    """Recall@100 per slice (95% CI), users with a positive in top n/200/500, cold numbers.

    Returns (report rows, EvalResult)."""
    k = cfg["eval"]["k_retrieval"]
    res = evaluate(recs[:, :k], prep["targets"], prep["slice_of_item"], cfg,
                   user_ids=prep["user_ids"])
    t = res.table[res.table["metric"] == f"Recall@{k}"].set_index("slice")
    rows = [{"window": w, "measure": f"Recall@{k}", "slice": s, "n_users": int(t.loc[s, "n_users"]),
             "value": t.loc[s, "mean"], "ci_lo": t.loc[s, "ci_lo"], "ci_hi": t.loc[s, "ci_hi"]}
            for s in t.index]
    n_users = len(prep["user_ids"])

    def add(measure, value):
        rows.append({"window": w, "measure": measure, "slice": "all", "n_users": n_users,
                     "value": value, "ci_lo": np.nan, "ci_hi": np.nan})

    print(f"Recall@{k} (mean [95% CI]): " + "; ".join(
        f"{s} {t.loc[s, 'mean']:.4f} [{t.loc[s, 'ci_lo']:.4f}, {t.loc[s, 'ci_hi']:.4f}] "
        f"n={int(t.loc[s, 'n_users']):,}" for s in t.index))
    no_cands = int((recs[:, 0] < 0).sum())
    add("users", n_users)
    add("users_without_candidates", no_cands)
    if no_cands:
        print(f"WARNING: {no_cands:,} of {n_users:,} users get no candidates (no liked item with "
              f"metadata before the cutoff, so the Two-Tower has no history for them).")
    for kk in (n, *INFO_K):
        top = recs[:, :kk]
        hit = sum(bool(tg & set(r[r >= 0].tolist())) for tg, r in zip(prep["targets"], top))
        add(f"users_with_hit@{kk}", hit)
        add(f"share_with_hit@{kk}", hit / max(n_users, 1))
        info = "" if kk == n else "  (information only)"
        print(f"Users with >= 1 positive in their top {kk}: {hit:,} of {n_users:,} "
              f"({hit / max(n_users, 1):.1%}){info}")
    cold = prep["cold_mask"]
    top = recs[:, :n]
    cold_found = sum(len({i for i in tg if cold[i]} & set(r.tolist()))
                     for tg, r in zip(prep["targets"], top))
    valid = top[top >= 0]
    cold_share = float(cold[valid].mean()) if len(valid) else float("nan")
    add(f"cold_positives@{n}", cold_found)
    add("cold_share_candidates", cold_share)
    add("n_candidates", len(valid))
    print(f"Cold positives found in the top {n}: {cold_found:,}. Cold share of all "
          f"{len(valid):,} candidates: {cold_share:.4f}.")
    return rows, res


def check_t1(res, tuning_csv: Path, run_name: str):
    """T1 Recall@100 (mean and CI, unrounded) must match the chosen run in the tuning table."""
    df = pd.read_csv(tuning_csv)
    mine = df[df["model"] == run_name].set_index("slice")
    if mine.empty:
        raise SystemExit(f"STOP: run '{run_name}' is not in {tuning_csv}. Check "
                         f"final.t1_checkpoint and the tuning table.")
    t = res.table[res.table["metric"] == "Recall@100"].set_index("slice")
    bad = []
    print(f"\nSanity check against the tuning table ({tuning_csv}, run {run_name}), "
          f"tolerance {SANITY_TOL}:")
    for s in SLICES:
        for got_col, exp_col in (("mean", "Recall@100"), ("ci_lo", "Recall@100_lo"),
                                 ("ci_hi", "Recall@100_hi")):
            got, exp = float(t.loc[s, got_col]), float(mine.loc[s, exp_col])
            d = got - exp
            print(f"  {s:>8} {got_col:>5}: got {got:.6f}, expected {exp:.6f}, diff {d:+.6f}")
            if not (abs(d) <= SANITY_TOL or (np.isnan(got) and np.isnan(exp))):
                bad.append(f"{s} {got_col} {got:.6f} vs {exp:.6f}")
    if bad:
        raise SystemExit("STOP: the T1 numbers do not match the tuning table: " + "; ".join(bad)
                         + ". Nothing was trained for T0/T2. Check the checkpoint and the data.")
    print("  PASS")


def find_tuning_csv(art: Path) -> Path:
    for p in (art / "results" / "val_tuning.csv", Path("reports") / "val_tuning.csv"):
        if p.exists():
            return p
    raise SystemExit("STOP: the tuning table was not found (artifacts/results/val_tuning.csv or "
                     "reports/val_tuning.csv); the T1 sanity check needs it.")


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, cfg: dict | None = None, resume: bool = False,
        final_path=FINAL_YAML, tuning_csv="auto",
        out_csv: str = "reports/candidate_report.csv") -> dict:
    """tuning_csv: path of the tuning table, 'auto' to look for it, None to skip the check (tests)."""
    cfg = load_final(final_path, cfg)
    art = Path(artifacts)
    final_dir = art / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    fixed = int(cfg["final"]["fixed_epochs"])
    params = dict(cfg["models"]["two_tower"], epochs=fixed)
    n = int(cfg["ranker"]["n_candidates"])
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    item_ids = np.empty(len(item_index), dtype=object)
    for i, j in item_index.items():
        item_ids[j] = i
    common = {"cutoffs": cutoffs, "item_index": item_index, "seed": cfg["seed"],
              "features_dir": feats}
    rows, cands = [], {}

    def candidates(w, model, check=None):
        print(f"\n=== {w}: candidates as of {w}, labels in {CAND_WINDOWS[w]} window ===")
        prep = rp.prepare_window(inter, items, item_index, cutoffs, CAND_WINDOWS[w], cfg,
                                 cut_name=w)
        knn = ContentKNN().fit(inter, items, cutoffs=cutoffs, window=w, item_index=item_index,
                               features_dir=feats)
        recs = model.recommend(prep["user_ids"], max(n, cfg["eval"]["k_retrieval"], *INFO_K),
                               prep["seen"])
        r, res = window_report(w, model, prep, recs, cfg, n)
        if check is not None:
            check(res)
        rows.extend(r)
        cands[w] = export_candidates(model, knn, prep["user_ids"], prep["seen"], n,
                                     art / f"candidates_{w}.parquet", item_ids, recs)
        return r

    def trained(w, model):
        rows.extend({"window": w, "measure": m, "slice": "all", "n_users": len(model.users),
                     "value": v, "ci_lo": np.nan, "ci_hi": np.nan}
                    for m, v in (("training_pairs", len(model.train_u)),
                                 ("epochs", len(model.history) if w != "T1" else fixed)))

    # T1 first: if it does not reproduce the tuning run, stop before spending GPU time on T0/T2.
    t1 = load_t1(inter, items, dict(common, window="T1"), params, art,
                 cfg["final"]["t1_checkpoint"], final_dir)
    trained("T1", t1)
    ck = cfg["final"]["t1_checkpoint"]
    run_name = Path(ck).parent.name if Path(ck).parent.name else tt.REFERENCE
    check = None
    if tuning_csv is not None:
        path = find_tuning_csv(art) if tuning_csv == "auto" else Path(tuning_csv)

        def check(res):
            check_t1(res, path, run_name)
    candidates("T1", t1, check)
    del t1
    free_memory()

    t0 = train_window("T0", inter, items, common, params, final_dir, resume)
    trained("T0", t0)
    r0 = candidates("T0", t0)
    del t0
    free_memory()
    hits = next(r["value"] for r in r0 if r["measure"] == f"users_with_hit@{n}")
    if hits < MIN_RANKER_USERS:
        print(f"\nWARNING: only {hits:,} T0 users have a positive in their top {n} "
              f"(fewer than {MIN_RANKER_USERS:,}). The ranker learns only from these users, so "
              f"its training data is small. Options (nothing changed; ask first): train the "
              f"ranker on the top-200/500 candidates; widen the ranker window "
              f"(split.ranker_frac_time); add ContentKNN candidates for cold items.")

    print("\n=== T2: train only (no candidates and no metrics here; final_test.py makes them) ===")
    t2 = train_window("T2", inter, items, dict(common, verbose=False), params, final_dir, resume)
    trained("T2", t2)
    print(f"T2: {len(t2.train_u):,} training pairs, {len(t2.history)} epochs. "
          f"Saved {final_dir / 'two_tower_T2.pt'}.")
    del t2
    free_memory()

    report = pd.DataFrame(rows, columns=["window", "measure", "slice", "n_users", "value",
                                         "ci_lo", "ci_hi"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    return {"report": report, "candidates": cands, "cfg": cfg}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Final Two-Tower copies T0/T1/T2 + T0/T1 candidates.")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted T0/T2 training from its _last.pt")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, resume=a.resume)
