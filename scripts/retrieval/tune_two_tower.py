"""Small Two-Tower tuning on the VALIDATION window: change one setting at a time, in 3 stages.

Usage:  python scripts/retrieval/tune_two_tower.py [--resume] [--config configs/dev_small.yaml]
                                         [--interim data/interim] [--artifacts artifacts]
Why: in the first run the hybrid Two-Tower was best at epoch 1 and then overfit (training loss kept
falling, validation got worse). The ID embeddings are the likely cause, so this script tries to
slow the model down or hold it back:
- Stage 1, learning rate (lr): 0.0003 and 0.0001.
- Stage 2, weight decay 1.0 with the stage 1 pick. AdamW shrinks every weight by lr x weight_decay
  each step, so a small value such as 1e-4 would do almost nothing.
- Stage 3, temperature tau 0.05 and 0.1 with the stage 2 pick (how sharp the softmax is).
Everything else comes from the config (id_dropout, logQ, sizes, batch size, seed, epochs,
patience), with the same early stopping on the same fixed 10,000 validation users.
Reference: the run_two_tower.py checkpoint artifacts/two_tower_T1.pt, loaded read-only (never retrained).

Pick rule after every stage, over all runs so far (reference included):
1. keep runs whose warm NDCG@10 is at least 95% of the best warm NDCG@10;
2. among them take the highest cold Recall@100;
3. switch to it only if its paired 95% CI against the current pick is entirely above 0 for
   cold Recall@100 or all Recall@100, and not entirely below 0 for either. Else keep the pick.

Checkpoints: artifacts/tuning/{run}/two_tower_T1[_last].pt. Finished runs are skipped;
--resume continues an interrupted run. Outputs: reports/val_tuning.csv and
artifacts/results/final.yaml (copy it to configs/final.yaml and commit it).
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import load_config
from novarec.eval.evaluate import compare
from novarec.models.two_tower import TwoTower
from scripts.retrieval import run_ablation as ra
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp

REFERENCE = "first_run"
# Validation Recall@100 of the first run (reports/val_two_tower.csv); the reference must reproduce these.
EXPECTED_REF = {"all": 0.0478, "cold": 0.0073, "longtail": 0.0012, "warm": 0.0910}
STAGES = [("lr", [3e-4, 1e-4]), ("weight_decay", [1.0]), ("tau", [0.05, 0.1])]
WARM_KEEP = 0.95                          # keep runs with warm NDCG@10 >= 95% of the best
DIFF_METRICS = ("Recall@100", "NDCG@10")


def run_name(p: dict) -> str:
    return f"lr{p['lr']:g}_wd{p['weight_decay']:g}_tau{p['tau']:g}"


# ---------------------------------------------------------------------- pick rule
def best_candidate(warm_ndcg: dict, cold_r100: dict) -> str:
    """Highest cold Recall@100 among runs with warm NDCG@10 >= 95% of the best warm NDCG@10."""
    top = max(warm_ndcg.values())
    ok = [r for r in warm_ndcg if warm_ndcg[r] >= WARM_KEEP * top]
    return max(ok, key=lambda r: cold_r100[r])


def should_switch(diff) -> tuple[bool, str]:
    """diff = compare(candidate, pick). Switch only on a clear win in cold or all Recall@100
    and no clear loss in either."""
    r = diff[diff["metric"] == "Recall@100"].set_index("slice")
    txt = {s: f"{s} Recall@100 {r.loc[s, 'mean_diff']:+.4f} "
              f"[{r.loc[s, 'ci_lo']:+.4f}, {r.loc[s, 'ci_hi']:+.4f}]" for s in ("cold", "all")}
    won = [s for s in ("cold", "all") if r.loc[s, "ci_lo"] > 0]
    lost = [s for s in ("cold", "all") if r.loc[s, "ci_hi"] < 0]
    detail = "; ".join(txt.values())
    if lost:
        return False, f"it is clearly worse on {' and '.join(lost)} ({detail})"
    if won:
        return True, f"it is clearly better on {' and '.join(won)} ({detail})"
    return False, f"the difference could be zero: the 95% CIs include 0 ({detail})"


def mean_of(res, s: str, m: str) -> float:
    t = res.table
    v = t[(t["slice"] == s) & (t["metric"] == m)]["mean"]
    return float(v.iloc[0]) if len(v) else float("nan")


def select(results: dict, current: str) -> tuple[str, str]:
    """Apply the 3-step pick rule; return (new pick, reason in plain words)."""
    warm = {r: mean_of(v["res"], "warm", "NDCG@10") for r, v in results.items()}
    cold = {r: mean_of(v["res"], "cold", "Recall@100") for r, v in results.items()}
    cand = best_candidate(warm, cold)
    if cand == current:
        return current, (f"{current} still has the highest cold Recall@100 ({cold[current]:.4f}) "
                         f"among runs within 95% of the best warm NDCG@10.")
    switch, why = should_switch(compare(results[cand]["res"], results[current]["res"]))
    if switch:
        return cand, f"switched to {cand}: compared with {current}, {why}."
    return current, f"kept {current}: the best candidate was {cand}, but {why}."


# ---------------------------------------------------------------------- training
def fit_run(name, params, folder, inter, items, common, eval_fn, resume) -> TwoTower:
    """Train one setting in its own folder (skip if finished, resume if asked)."""
    args = dict(common, params=params, ckpt_dir=folder)
    if ra.is_finished(folder, params["epochs"]):
        print(f"\n--- {name}: skipping, already finished ({folder}) ---")
        return TwoTower().fit(inter, items, from_checkpoint=True, **args)
    last_path = folder / f"{ra.CKPT}_last.pt"
    if resume and last_path.exists():
        last = ra._read(last_path)
        if last is None or ra._ended(last, params["epochs"]):    # damaged: nothing to resume
            print(f"{name}: checkpoint files are damaged; training again from scratch.")
            resume = False
    print(f"\n--- {name}: training, checkpoints in {folder} ---")
    return TwoTower().fit(inter, items, eval_fn=eval_fn, resume=resume, **args)


def warn_if_epoch_limit(name, folder: Path, epochs: int):
    last = ra._read(folder / f"{ra.CKPT}_last.pt")
    if last is not None and not last["done"]:
        print(f"WARNING: {name} hit the maximum of {epochs} epochs without early stopping; "
              f"the best epoch may lie beyond the limit.")


def check_reference(res, expected: dict):
    got = {s: round(mean_of(res, s, "Recall@100"), 4) for s in expected}
    bad = {s: (got[s], expected[s]) for s in expected if got[s] != round(expected[s], 4)}
    if bad:
        raise SystemExit(f"STOP: the reference does not reproduce the first run's Recall@100 "
                         f"(got, expected): {bad}. Check data/checkpoint before tuning.")
    print(f"Reference reproduces the first run's Recall@100: {got}  PASS")


# ---------------------------------------------------------------------- outputs
def add_columns(table, results, info):
    """best_epoch, stage, settings and the paired diff vs the reference for each row."""
    for col, key in (("best_epoch", "best_epoch"), ("stage", "stage"), ("lr", "lr"),
                     ("weight_decay", "weight_decay"), ("tau", "tau")):
        table.insert(table.columns.get_loc("n_users"), col, table["model"].map(
            lambda r, k=key: info[r][k]))
    for m in DIFF_METRICS:
        for c in ("", "_lo", "_hi"):
            table[f"{m}_diff{c}"] = np.nan
    for r in results:
        if r == REFERENCE:
            continue
        d = compare(results[r]["res"], results[REFERENCE]["res"]).set_index(["slice", "metric"])
        for i in table.index[table["model"] == r]:
            for m in DIFF_METRICS:
                if (table.at[i, "slice"], m) not in d.index:
                    continue
                row = d.loc[(table.at[i, "slice"], m)]
                table.loc[i, [f"{m}_diff", f"{m}_diff_lo", f"{m}_diff_hi"]] = \
                    [row["mean_diff"], row["ci_lo"], row["ci_hi"]]
    return table


def final_yaml(info: dict, pick: str) -> dict:
    p = info[pick]
    ckpt = "two_tower_T1.pt" if pick == REFERENCE else f"tuning/{pick}/{ra.CKPT}.pt"
    return {"models": {"two_tower": {"lr": float(p["lr"]), "weight_decay": float(p["weight_decay"]),
                                     "tau": float(p["tau"]), "id_dropout": float(p["id_dropout"])}},
            "final": {"fixed_epochs": int(p["best_epoch"]), "t1_checkpoint": ckpt}}


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, out_csv: str = "reports/val_tuning.csv",
        cfg: dict | None = None, resume: bool = False,
        expect_reference: dict | None = EXPECTED_REF) -> dict:
    cfg = cfg or load_config()
    art = Path(artifacts)
    base = dict(cfg["models"]["two_tower"])
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    prep = rm.validation_prep(inter, items, item_index, cutoffs, cfg)
    eval_fn = rm.make_eval_fn(prep, cfg)
    common = {"cutoffs": cutoffs, "window": rp.WINDOWS["validation"], "item_index": item_index,
              "seed": cfg["seed"], "features_dir": feats}

    def score(name, model, params, stage):
        results[name] = rp.score_window(model, prep, cfg, feats)
        info[name] = dict(params, best_epoch=int(model.best_epoch) + 1, stage=stage)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results, info = {}, {}
    main = art / f"{ra.CKPT}.pt"
    if not main.exists():
        raise FileNotFoundError(f"{main} not found. Run scripts/retrieval/run_two_tower.py first.")
    print(f"\n--- {REFERENCE}: loading the run_two_tower.py checkpoint {main} (not retrained) ---")
    ref = TwoTower().fit(inter, items, params=base, ckpt_dir=art, from_checkpoint=True, **common)
    score(REFERENCE, ref, base, "reference")
    del ref
    warn_if_epoch_limit(REFERENCE, art, base["epochs"])
    if expect_reference is not None:
        check_reference(results[REFERENCE]["res"], expect_reference)

    pick = REFERENCE
    for n, (key, values) in enumerate(STAGES, start=1):
        for v in values:
            params = dict(base)                    # current pick's settings, one key changed
            params.update({k: info[pick][k] for k in ("lr", "weight_decay", "tau")})
            params[key] = v
            name = run_name(params)
            folder = art / "tuning" / name
            model = fit_run(name, params, folder, inter, items, common, eval_fn, resume)
            score(name, model, params, f"{n}: {key}")
            del model
            warn_if_epoch_limit(name, folder, params["epochs"])
        pick, why = select(results, pick)
        print(f"\n>>> Pick after stage {n} ({key}): {pick}. Reason: {why}")

    others = [r for r in results if r != REFERENCE]
    table = rb.report(results, [(r, REFERENCE) for r in others], out_csv,
                      diff_metrics=DIFF_METRICS)
    table = add_columns(table, results, info)
    table.to_csv(out_csv, index=False)
    print("\nBest epoch (1-based) per run: "
          + ", ".join(f"{r} {info[r]['best_epoch']}" for r in results))

    if pick == REFERENCE:
        print("\nKept the first settings: no tuned run was clearly better.")
    else:
        print(f"\nFinal pick: {pick} (best epoch {info[pick]['best_epoch']}).")
    final = final_yaml(info, pick)
    out_yaml = art / "results" / "final.yaml"
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(final, sort_keys=False)
    out_yaml.write_text(text)
    print(f"\nSaved {out_yaml} (copy it to configs/final.yaml and commit):\n{text}")
    return {"results": results, "table": table, "info": info, "pick": pick, "final": final,
            "final_path": out_yaml}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Two-Tower tuning (validation window only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--config", default=None, help="override file, e.g. configs/dev_small.yaml")
    ap.add_argument("--out", default="reports/val_tuning.csv")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its _last.pt")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.out, load_config(a.config), a.resume)
