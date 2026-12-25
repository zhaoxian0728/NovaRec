"""Day 8a: MMR re-ranker + rules on VALIDATION (T1). Nothing is retrained.

Usage:  python scripts/ranking/run_rerank.py [--interim data/interim] [--artifacts artifacts]
Reads configs/final.yaml (merged on default.yaml), artifacts/ranked_T1.parquet (Day 7b),
artifacts/features/T1/{content.npy, categories.npz}, artifacts/features/item_index.json, the
full interim data, artifacts/cutoffs.json and reports/val_ranker.csv (or its copy in
artifacts/results/). Fails clearly if one is missing.

Stages (same users, same 100 candidates each):
  A = Two-Tower order, B = ranker order, C = B + MMR for each lam in LAMBDAS,
  D = C at the chosen lam + category cap + cold floor (settings from cfg["rerank"]).
Each stage keeps all 100 items: its new top 10, then the rest in ranker order.
The lambda / rules choice follows a rule fixed before any numbers were seen (choose_lambda,
choose_rules). The script PRINTS the block for configs/final.yaml; it never writes it.
There is deliberately no option for the test window (CLAUDE.md rule 4).

Outputs: reports/val_rerank.csv, reports/figures/val_rerank.png.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.data import eda, split
from novarec.eval.bootstrap import paired_bootstrap_diff
from novarec.eval.diversity import beyond_accuracy, intra_list_diversity_batch
from novarec.eval.evaluate import compare, evaluate
from novarec.rerank.mmr import apply_rules, full_order, mmr, mmr_batch
from novarec.utils.seed import set_seed
from scripts.ranking import run_ranker as rr
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw

LAMBDAS = (0.7, 0.85, 1.0)     # docs/02; fixed before seeing numbers. 1.0 = MMR off
KEEP = 0.98                    # criterion 5: lose at most 2% (relative) of stage B's NDCG@10
MMR_CHECK_USERS = 200          # real users on which the batch MMR is compared with the 1-user one
MMR_CHECK_MAX_DIFF = 2         # more differing users than this (1% of 200) -> stop
BEYOND = ("diversity", "distinct_leaf", "cold_share", "coverage")
STAGE_A, STAGE_B = rr.STAGE_A, rr.STAGE_B


def stage_c(lam: float) -> str:
    return f"C_mmr_{lam}"


def stage_d(lam: float) -> str:
    return f"D_mmr_{lam}_rules"


# ---------------------------------------------------------------------- inputs
def input_paths(art: Path, rep: Path) -> dict:
    """Every Day 8a input file, checked before anything big is loaded."""
    ranked = art / "ranked_T1.parquet"
    if not ranked.exists():
        raise FileNotFoundError(f"{ranked} not found. Run scripts/ranking/run_ranker.py (Day 7b, "
                                f"notebooks/07_ranker.ipynb) first.")
    for f in ("content.npy", "categories.npz"):
        p = art / "features" / "T1" / f
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run scripts/data/run_features.py first.")
    for p in (rep / "val_ranker.csv", art / "results" / "val_ranker.csv"):
        if p.exists():
            return {"ranked": ranked, "val_ranker": p}
    raise FileNotFoundError(f"val_ranker.csv not found in {rep} or {art / 'results'}. Run "
                            f"scripts/ranking/run_ranker.py (Day 7b) first; the sanity check needs it.")


def score_matrix(ranked: pd.DataFrame, user_ids, width: int) -> np.ndarray:
    """[n_users, width] ranker scores laid out like to_recs(ranked, 'ranker_rank'); NaN pad."""
    row = pd.Index(user_ids).get_indexer(ranked["user_id"])
    out = np.full((len(user_ids), width), np.nan, dtype=np.float32)
    out[row, ranked["ranker_rank"].to_numpy() - 1] = ranked["ranker_score"].to_numpy()
    return out


def to_items(base: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Positions (into the ranker order) -> item indices; -1 stays -1."""
    return np.where(order >= 0, np.take_along_axis(base, np.clip(order, 0, None), axis=1), -1)


# ---------------------------------------------------------------------- stages
def stage_c_order(scores, base, content, lam: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(MMR top-k positions [n, k], full order [n, m])."""
    top = mmr_batch(scores, base, content, k=k, lam=lam)
    return top, full_order(top, base >= 0)


def stage_d_order(order_c, leaf_pos, cold_pos, cap: int, cold_floor: bool, k: int):
    """Rules applied per user on the stage C order. Returns (order [n, m], info counts,
    filled flag per user)."""
    out = np.full_like(order_c, -1)
    filled = np.zeros(len(order_c), dtype=bool)
    counts = Counter()
    for u in range(len(order_c)):
        o = order_c[u][order_c[u] >= 0]
        if len(o) == 0:
            continue
        new, info = apply_rules(o, leaf_pos[u], cold_pos[u], cap=cap, cold_floor=cold_floor,
                                k=k)
        out[u, :len(new)] = new
        filled[u] = info["filled"]
        counts.update(key for key, v in info.items() if v)
    return out, counts, filled


def per_user_diversity(recs: np.ndarray, content: np.ndarray, k: int,
                       chunk: int = 8192) -> np.ndarray:
    """Intra-list diversity of each user's top k (same maths as beyond_accuracy)."""
    top = recs[:, :k]
    out = np.empty(len(top))
    for a in range(0, len(top), chunk):
        t = top[a:a + chunk]
        out[a:a + chunk] = intra_list_diversity_batch(content[np.clip(t, 0, None)], t >= 0)
    return out


# ---------------------------------------------------------------------- checks
def check_mmr_agrees(scores, base, content, top, lam: float, k: int, seed: int) -> int:
    """Batch MMR vs the 1-user reference on a seeded sample of users. Tiny float rounding can
    flip near-ties, so up to MMR_CHECK_MAX_DIFF differing users are allowed."""
    users = np.flatnonzero((base >= 0).any(axis=1))
    pick = np.random.default_rng(seed).choice(users, min(MMR_CHECK_USERS, len(users)),
                                              replace=False)
    n_diff = 0
    for u in pick:
        v = base[u] >= 0
        ref = mmr(scores[u, v], content[base[u, v]], k=k, lam=lam)
        n_diff += not np.array_equal(ref, top[u][top[u] >= 0])
    ok = n_diff <= MMR_CHECK_MAX_DIFF
    print(f"Sanity check: batch vs 1-user MMR (lam={lam}): {n_diff} of {len(pick)} users "
          f"differ (allowed {MMR_CHECK_MAX_DIFF}): {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("STOP: the batch MMR does not match the 1-user MMR.")
    return n_diff


def check_lambda_one(rec_c1: np.ndarray, rec_b: np.ndarray) -> None:
    same = np.array_equal(rec_c1, rec_b)
    print(f"Sanity check: C at lam=1.0 equals B for every user: {'PASS' if same else 'FAIL'}")
    if not same:
        raise SystemExit("STOP: MMR with lam=1.0 changed the ranker order.")


def check_beyond(beyond: dict, val_csv: Path) -> None:
    """Stages A and B: top-10 beyond-accuracy numbers equal the Day 7b table."""
    ref = pd.read_csv(val_csv)
    ref = ref[ref["slice"] == "all"].set_index("model")
    bad = [f"{s} {key} {beyond[s][key]:.6f} vs {ref.loc[s, key]:.6f}"
           for s in (STAGE_A, STAGE_B) for key in BEYOND
           if not abs(beyond[s][key] - ref.loc[s, key]) <= rr.SANITY_TOL]
    print(f"Sanity check: A and B beyond-accuracy vs {val_csv}: {'FAIL' if bad else 'PASS'}")
    if bad:
        raise SystemExit("STOP: beyond-accuracy numbers differ from val_ranker.csv: "
                         + "; ".join(bad))


def check_cap(rec_d: np.ndarray, leaf: np.ndarray, filled: np.ndarray, cap: int, k: int,
              counts: Counter) -> None:
    """No known leaf more than `cap` times in a stage D top k, except for 'filled' users."""
    top = rec_d[:, :k]
    lf = np.where(top >= 0, leaf[np.clip(top, 0, None)], 0)
    over = np.array([max(Counter(r[r != 0]).values(), default=0) > cap for r in lf])
    bad = int((over & ~filled).sum())
    print(f"Sanity check: category cap ({cap} per known leaf) in stage D top {k}: "
          f"{'PASS' if bad == 0 else 'FAIL'}. Users filled from skipped items: "
          f"{int(filled.sum()):,} (over the cap: {int(over.sum()):,}); cold item swapped in: "
          f"{counts['cold_swapped']:,}; cold swap blocked by the cap: {counts['cold_blocked']:,}.")
    if bad:
        raise SystemExit(f"STOP: {bad} users break the category cap without needing a fill.")


# ---------------------------------------------------------------------- decisions
def choose_lambda(rows: list[dict], ndcg_b: float, keep: float = KEEP) -> tuple[float, list]:
    """rows: one dict per lam with ndcg, diversity, div_ci_lo (C minus B).
    A lam < 1 qualifies if ndcg >= keep * ndcg_b and div_ci_lo > 0. Pick the qualifying lam
    with the highest diversity; none -> 1.0 (MMR off). Returns (lam, rows + 'qualifies')."""
    out = [dict(r, qualifies=bool(r["lam"] < 1.0 and r["ndcg"] >= keep * ndcg_b
                                  and r["div_ci_lo"] > 0)) for r in rows]
    ok = [r for r in out if r["qualifies"]]
    return (max(ok, key=lambda r: r["diversity"])["lam"] if ok else 1.0), out


def choose_rules(ndcg_d: float, ndcg_b: float, keep: float = KEEP) -> bool:
    return bool(ndcg_d >= keep * ndcg_b)


def _ratio(a: float, b: float) -> str:
    return f"{a / b:.1%}" if b > 0 else "n/a (B is 0)"


def print_lambda_choice(rows: list[dict], lam: float, ndcg_b: float, k: int) -> None:
    print("\n=== Choosing lambda (rule fixed in advance; criterion 5) ===")
    print(f"Stage B NDCG@{k} (all): {ndcg_b:.6f}; {KEEP:.0%} of it: {KEEP * ndcg_b:.6f}")
    for r in rows:
        if r["lam"] >= 1.0:
            print(f"  lam {r['lam']}: MMR off (reference, never qualifies)")
            continue
        print(f"  lam {r['lam']}: NDCG@{k} {r['ndcg']:.6f} ({_ratio(r['ndcg'], ndcg_b)} of B, "
              f">= {KEEP:.0%}: {'yes' if r['ndcg'] >= KEEP * ndcg_b else 'no'}); diversity "
              f"{r['diversity']:.4f}; change vs B {r['div_diff']:+.4f} "
              f"[{r['div_ci_lo']:+.4f}, {r['div_ci_hi']:+.4f}] (above 0: "
              f"{'yes' if r['div_ci_lo'] > 0 else 'no'}) -> "
              f"{'QUALIFIES' if r['qualifies'] else 'does not qualify'}")
    if lam < 1.0:
        print(f"Chosen lambda: {lam}. Criterion 5 HOLDS on validation.")
    else:
        print("Chosen lambda: 1.0 (MMR off). No lambda below 1.0 qualifies: criterion 5 does "
              "NOT hold on validation.")


# ---------------------------------------------------------------------- outputs
def rerank_table(table, diffs: dict, div_diffs: dict, beyond: dict, k: int) -> pd.DataFrame:
    """results_table rows + paired diffs (vs B on C/D rows, vs C on D rows) + diversity diffs
    and beyond-accuracy numbers on the 'all' rows."""
    out = table.copy()
    for ref in ("B", "C"):
        for m in (f"Recall@{k}", f"NDCG@{k}"):
            for col, src in (("", "mean_diff"), ("_lo", "ci_lo"), ("_hi", "ci_hi")):
                vals = []
                for mod, s in zip(out["model"], out["slice"]):
                    d = diffs.get((mod, ref))
                    vals.append(np.nan if d is None else
                                float(d[(d["metric"] == m) & (d["slice"] == s)][src].iloc[0]))
                out[f"{m}_diff_vs_{ref}{col}"] = vals
        for j, col in enumerate(("", "_lo", "_hi")):
            out[f"diversity_diff_vs_{ref}{col}"] = [
                div_diffs[(mod, ref)][j] if s == "all" and (mod, ref) in div_diffs else np.nan
                for mod, s in zip(out["model"], out["slice"])]
    for key in BEYOND:
        out[key] = [beyond[mod][key] if s == "all" else np.nan
                    for mod, s in zip(out["model"], out["slice"])]
    return out


def plot_stages(beyond: dict, ndcg: dict, path: Path, k: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    points = {}                              # identical points (B and C at lam 1.0) share a label
    for s, y in ndcg.items():
        points.setdefault((beyond[s]["diversity"], y), []).append(s)
    xs, ys = zip(*points)
    ax.scatter(xs, ys, s=64, color="#257de0", edgecolor="white", linewidth=2, zorder=3)
    for j, ((x, y), names) in enumerate(sorted(points.items())):
        ax.annotate(" = ".join(names), (x, y), xytext=(6, 7 if j % 2 == 0 else -14),
                    textcoords="offset points", fontsize=9, color="#191919")
    ax.set_xlabel(f"intra-list diversity of the top {k} (higher = more varied)")
    ax.set_ylabel(f"NDCG@{k}, all validation users")
    ax.set_title("Re-ranking stages on validation: accuracy vs diversity", color="#191919")
    ax.grid(color="#e5e5e5", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.margins(x=0.15, y=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
        reports: str = "reports") -> dict:
    art, rep = Path(artifacts), Path(reports)
    paths = input_paths(art, rep)
    cfg = tw.load_final(final_path, cfg)
    set_seed(cfg["seed"])
    k_ret, k = cfg["eval"]["k_retrieval"], cfg["eval"]["k_rank"]
    rcfg = cfg["rerank"]
    cap, cold_floor = int(rcfg["category_cap"]), bool(rcfg["cold_floor"])
    ev = cfg["eval"]
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    content = rr.load_content(feats, "T1")
    rr.check_inputs(items, content, item_index, "T1")
    leaf = np.load(Path(feats) / "T1" / "categories.npz")["leaf"]
    print(f"rerank settings: lambdas {LAMBDAS}, category_cap {cap}, cold_floor {cold_floor}, "
          f"top {k}, seed {cfg['seed']}")

    print(f"\n=== Validation: ranked T1 candidates, cutoff {eda.to_date(cutoffs['T1'])} ===")
    prep = rp.prepare_window(inter, items, item_index, cutoffs, "validation", cfg)
    del inter
    user_ids = prep["user_ids"]
    ranked = pd.read_parquet(paths["ranked"])
    n_catalog = len(split.eligible_catalog(items, cutoffs, "validation"))
    print(f"Validation users: {len(user_ids):,} ({ranked['user_id'].nunique():,} with candidates).")

    # Ranker order as positions -> items; scores, leaf and cold per position.
    base = rr.to_recs(ranked, "ranker_rank", user_ids, item_index, k_ret)
    scores = score_matrix(ranked, user_ids, base.shape[1])
    valid = base >= 0
    leaf_pos = np.where(valid, leaf[np.clip(base, 0, None)], 0)
    cold_pos = valid & prep["cold_mask"][np.clip(base, 0, None)]

    recs = {STAGE_A: rr.to_recs(ranked, "tt_rank", user_ids, item_index, k_ret), STAGE_B: base}
    del ranked
    orders = {}
    print()
    for lam in LAMBDAS:
        top, orders[lam] = stage_c_order(scores, base, content, lam, k)
        check_mmr_agrees(scores, base, content, top, lam, k, cfg["seed"])
        recs[stage_c(lam)] = to_items(base, orders[lam])
    check_lambda_one(recs[stage_c(1.0)], recs[STAGE_B])

    def score(stage):
        res = evaluate(recs[stage], prep["targets"], prep["slice_of_item"], cfg, user_ids=user_ids)
        return {"res": res, "cutoff": prep["cutoff"],
                "beyond": beyond_accuracy(recs[stage], "T1", prep["cold_mask"], n_catalog, k=k,
                                          features_dir=feats)}

    results = {s: score(s) for s in recs}
    div = {s: per_user_diversity(recs[s], content, k) for s in recs}

    def div_diff(a, b):
        return paired_bootstrap_diff(div[a], div[b], ev["bootstrap_samples"], ev["ci_level"],
                                     cfg["seed"])

    def ndcg(stage):
        t = results[stage]["res"].table
        return float(t[(t["slice"] == "all") & (t["metric"] == f"NDCG@{k}")]["mean"].iloc[0])

    ndcg_b = ndcg(STAGE_B)
    rows = []
    for lam in LAMBDAS:
        d = div_diff(stage_c(lam), STAGE_B)
        rows.append({"lam": lam, "ndcg": ndcg(stage_c(lam)),
                     "diversity": results[stage_c(lam)]["beyond"]["diversity"],
                     "div_diff": d[0], "div_ci_lo": d[1], "div_ci_hi": d[2]})
    lam_star, rows = choose_lambda(rows, ndcg_b)
    print_lambda_choice(rows, lam_star, ndcg_b, k)

    # Stage D at the chosen lambda.
    sd, sc = stage_d(lam_star), stage_c(lam_star)
    order_d, counts, filled = stage_d_order(orders[lam_star], leaf_pos, cold_pos, cap,
                                            cold_floor, k)
    recs[sd] = to_items(base, order_d)
    results[sd] = score(sd)
    div[sd] = per_user_diversity(recs[sd], content, k)
    print()
    for s, rec in recs.items():
        if s != STAGE_B:
            rr.check_same_items(rec, recs[STAGE_B], results[s]["res"],
                                results[STAGE_B]["res"], k_ret, names=(s, STAGE_B))
    check_cap(recs[sd], leaf, filled, cap, k, counts)

    # Table + paired differences (printed), then the A/B check against Day 7b.
    out_csv = rep / "val_rerank.csv"
    pairs = [(stage_c(lam), STAGE_B) for lam in LAMBDAS] + [(sd, sc), (sd, STAGE_B)]
    table = rb.report(results, pairs, str(out_csv), diff_metrics=[f"Recall@{k}", f"NDCG@{k}"])
    for s in (STAGE_A, STAGE_B):
        rr.check_stage_a(table, paths["val_ranker"], s, stage=s, label="val_ranker.csv")
    check_beyond({s: results[s]["beyond"] for s in results}, paths["val_ranker"])

    diffs = {(a, "B" if b == STAGE_B else "C"): compare(results[a]["res"], results[b]["res"])
             for a, b in pairs}
    div_diffs = {(stage_c(r["lam"]), "B"): (r["div_diff"], r["div_ci_lo"], r["div_ci_hi"])
                 for r in rows}
    div_diffs[(sd, "C")] = div_diff(sd, sc)
    div_diffs[(sd, "B")] = div_diff(sd, STAGE_B)
    print("\n=== Paired difference in per-user top-10 diversity (mean_diff [95% CI]) ===")
    for (a, ref), (m, lo, hi) in div_diffs.items():
        print(f"  {a} minus {STAGE_B if ref == 'B' else sc}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    ndcg_d = ndcg(sd)
    use_rules = choose_rules(ndcg_d, ndcg_b)
    print(f"\n=== Rules (category cap {cap}, cold floor {cold_floor}) ===")
    print(f"Stage D ({sd}) NDCG@{k} (all): {ndcg_d:.6f} = {_ratio(ndcg_d, ndcg_b)} of stage B "
          f"({ndcg_b:.6f}); needs >= {KEEP:.0%} -> use_rules: {str(use_rules).lower()}")
    block = f"rerank:\n  mmr_lambda: {lam_star}\n  use_rules: {str(use_rules).lower()}"
    print("\nAdd this block to configs/final.yaml (the script does not write it):\n" + block)

    # ------------------------------------------------------------ save
    beyond = {s: r["beyond"] for s, r in results.items()}
    rerank_table(table, diffs, div_diffs, beyond, k).to_csv(out_csv, index=False)
    png = rep / "figures" / "val_rerank.png"
    plot_stages(beyond, {s: ndcg(s) for s in results}, png, k)
    for p in (out_csv, png):
        print(f"Saved {p}")
    return {"table": table, "diffs": diffs, "div_diffs": div_diffs, "lambda": lam_star,
            "lambda_rows": rows, "use_rules": use_rules, "recs": recs, "user_ids": user_ids,
            "rule_counts": counts, "yaml_block": block}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MMR + rules on the ranked validation (T1) lists.")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts)
