"""Train the XGBoost ranker on the T0 window and score it on VALIDATION (T1).

Usage:  python scripts/ranking/run_ranker.py [--interim data/interim] [--artifacts artifacts]
Reads configs/final.yaml (merged on default.yaml), artifacts/candidates_T0.parquet and
artifacts/candidates_T1.parquet (train_windows.py), artifacts/features/{T0,T1}/content.npy and the full
data. Fails clearly on sample-only data or missing files.

Training: T0 candidates, features as of T0 (T0 content), labels = positives in [T0, T1). Only
users with >= 1 positive among their candidates can teach the ranker; the rest are dropped.
Validation: T1 candidates, features as of T1 (T1 content), all validation users.
  Stage A = Two-Tower order. Stage B = the same items sorted by ranker score (ties: Two-Tower).
There is deliberately no option for the test window.

Outputs: reports/val_ranker.csv, reports/ranker_importance.csv,
reports/figures/ranker_importance.png, artifacts/ranker_val.json (model),
artifacts/ranker_val_features.json (feature names in order + settings),
artifacts/ranked_T1.parquet (user_id, item_id, tt_rank, ranker_score, ranker_rank; for run_rerank.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.data import eda, split
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import compare, evaluate
from novarec.ranking.features import FEATURE_COLS, _path, build_ranker_table
from novarec.ranking.xgb_ranker import feature_importance, rerank_candidates, train_ranker
from novarec.utils.seed import set_seed
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw

EXPECTED_T0 = (2839, 35945)      # (users kept, T0 users) from reports/candidate_report.csv
SANITY_TOL = 1e-4                # stage A may differ from the tuning table by at most this
GAIN_WARN = 0.80                 # tt_score + rank above this share of total gain -> warning
STAGE_A, STAGE_B = "A_two_tower", "B_ranker"
WINDOW_CUT = {"ranker_A": "T0", "ranker_B": "T1"}   # ranker label window -> its feature cutoff


# ---------------------------------------------------------------------- inputs
def candidate_paths(art: Path) -> dict:
    """Both candidate files, checked before anything else is loaded."""
    paths = {w: art / f"candidates_{w}.parquet" for w in ("T0", "T1")}
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run scripts/retrieval/train_windows.py "
                                    "first.")
    return paths


def load_content(feats: str, w: str) -> np.ndarray:
    p = Path(feats) / w / "content.npy"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: the ranker needs the {w} content vectors "
                                f"(run scripts/data/run_features.py).")
    return np.load(p)


def check_inputs(items, content, item_index, w: str) -> None:
    """Every optional input of build_ranker_table must really be there."""
    missing = [c for c in ("first_ts", "categories") if c not in items]
    if missing:
        raise SystemExit(f"STOP: items.parquet has no column(s) {missing}; is_cold / age / "
                         f"category features would be empty.")
    if content is None or len(content) != len(item_index):
        raise SystemExit(f"STOP: {w} content has {0 if content is None else len(content)} rows "
                         f"but item_index.json has {len(item_index)} items.")
    print(f"inputs {w}: content {content.shape[0]:,}x{content.shape[1]}, item_index "
          f"{len(item_index):,}, items.first_ts yes, items.categories yes")


def category_check(items: pd.DataFrame) -> dict:
    """Same logic as features.category_codes, printed as counts."""
    paths = [_path(v) for v in items["categories"]]
    firsts = Counter(p[0] for p in paths if p)
    root = firsts.most_common(1)[0][0] if firsts else None
    with_root = sum(1 for p in paths if p and p[0] == root)
    empty = sum(1 for p in paths if not p)
    stripped = [p[1:] if p and p[0] == root else p for p in paths]
    level2 = {p[0] for p in stripped if p}
    out = {"root": root, "items": len(paths), "with_root": with_root, "empty": empty,
           "missing_root": len(paths) - with_root - empty, "level2_names": len(level2)}
    print(f"Category check: root '{root}'; {with_root:,} of {len(paths):,} items start with it; "
          f"{empty:,} have no categories; {out['missing_root']:,} miss the root; "
          f"{len(level2)} second-level names.")
    return out


def check_features(table: pd.DataFrame, name: str) -> None:
    """Print % missing / min / max per feature; stop if one is empty or nothing is cold."""
    print(f"\nFeature check, {name} table ({len(table):,} rows):")
    empty = []
    for c in FEATURE_COLS:
        v = table[c].to_numpy(np.float64)
        miss = float(np.isnan(v).mean()) if len(v) else 1.0
        lo, hi = (np.nanmin(v), np.nanmax(v)) if miss < 1 else (np.nan, np.nan)
        print(f"  {c:>22}: missing {miss:7.2%}  min {lo:12.4f}  max {hi:12.4f}")
        if miss == 1.0:
            empty.append(c)
    if empty:
        raise SystemExit(f"STOP: {name} feature(s) {empty} are 100% missing. An input of "
                         f"build_ranker_table (content, categories, first_ts) is not reaching it.")
    if not (table["is_cold"] == 1).any():
        raise SystemExit(f"STOP: is_cold is 0 (or missing) on every {name} row; cold items "
                         f"should appear among the candidates. Check items.first_ts.")


# ---------------------------------------------------------------------- tables
def training_table(inter, items, cands, cutoffs, item_index, content, cfg,
                   expect_t0=EXPECTED_T0, window: str = "ranker_A") -> pd.DataFrame:
    """Ranker training table for users with >= 1 positive candidate. Default window ranker_A:
    features as of T0, y from [T0, T1). final_test.py passes ranker_B (as of T1, y from [T1, T2))."""
    C, lo, hi = split.eval_windows(cutoffs)[window]
    tg, _ = split.eval_targets(inter, items, C, lo, hi, cfg["split"]["longtail_max_train_interactions"])
    labels = tg[["user_id", "item_id"]].drop_duplicates()
    hit = cands[["user_id", "item_id"]].merge(labels, on=["user_id", "item_id"])
    kept = np.sort(hit["user_id"].unique())
    total, in_file = tg["user_id"].nunique(), cands["user_id"].nunique()
    print(f"\n{WINDOW_CUT[window]} users kept (>= 1 positive among their candidates): "
          f"{len(kept):,} of {total:,}; "
          f"dropped {total - len(kept):,}." + (f" ({in_file:,} users in the candidate file.)"
                                                if in_file != total else ""))
    if expect_t0 is not None and (len(kept), total) != tuple(expect_t0):
        raise SystemExit(f"STOP: expected {expect_t0[0]:,} kept of {expect_t0[1]:,} (candidate "
                         f"report), got {len(kept):,} of {total:,}. Check the checkpoint and the data.")
    cap = int(cfg["ranker"]["max_users"])
    if len(kept) > cap:
        kept = np.sort(np.random.default_rng(cfg["seed"]).choice(kept, cap, replace=False))
        print(f"ranker.max_users: using a seeded sample of {cap:,} users.")
    mine = cands[cands["user_id"].isin(set(kept))]
    return build_ranker_table(mine, inter, items, as_of=C, labels=labels, content=content,
                              item_index=item_index)


def validation_table(inter, items, cands, cutoffs, item_index, content,
                     as_of: float | None = None) -> pd.DataFrame:
    """Scoring table, no labels. Features as of T1 (default) or `as_of` (final_test.py: T2)."""
    as_of = cutoffs["T1"] if as_of is None else as_of
    return build_ranker_table(cands, inter, items, as_of=as_of, content=content,
                              item_index=item_index)


def to_recs(ranked: pd.DataFrame, rank_col: str, user_ids, item_index, width: int) -> np.ndarray:
    """[n_users, width] item indices in `rank_col` order; users without candidates = all -1."""
    row = pd.Index(user_ids).get_indexer(ranked["user_id"])
    if (row < 0).any():
        raise SystemExit("STOP: the candidate file has users that are not evaluation users.")
    col = ranked[rank_col].to_numpy() - 1
    width = max(width, int(col.max()) + 1 if len(col) else 0)
    recs = np.full((len(user_ids), width), -1, dtype=np.int64)
    recs[row, col] = ranked["item_id"].map(item_index).to_numpy()
    return recs


# ---------------------------------------------------------------------- checks
def check_stage_a(table: pd.DataFrame, tuning_csv: Path, run_name: str, stage: str = STAGE_A,
                  label: str = "the tuning table") -> None:
    """`stage` (default: A, Two-Tower order) must equal row `run_name` of a saved table
    (default: the chosen tuning run): every metric, mean and CI."""
    df = pd.read_csv(tuning_csv)
    ref = df[df["model"] == run_name].set_index("slice")
    if ref.empty:
        raise SystemExit(f"STOP: run '{run_name}' is not in {tuning_csv}.")
    mine = table[table["model"] == stage].set_index("slice")
    bad = []
    print(f"\nSanity check: {stage} vs {tuning_csv} (run {run_name}), tolerance {SANITY_TOL}")
    for s in [s for s in mine.index if s in ref.index]:
        for m in rb.METRICS:
            for c in (m, f"{m}_lo", f"{m}_hi"):
                got, exp = float(mine.loc[s, c]), float(ref.loc[s, c])
                if not (abs(got - exp) <= SANITY_TOL or (np.isnan(got) and np.isnan(exp))):
                    bad.append(f"{s} {c} {got:.6f} vs {exp:.6f}")
    if bad:
        raise SystemExit(f"STOP: {stage} does not match {label}: " + "; ".join(bad))
    print("  PASS")


def check_same_items(rec_a, rec_b, res_a, res_b, k_ret: int, names=("A", "B")) -> None:
    same_sets = np.array_equal(np.sort(rec_a, axis=1), np.sort(rec_b, axis=1))
    same_r = all(np.array_equal(res_a.per_user[(s, m)], res_b.per_user[(s, m)], equal_nan=True)
                 for (s, m) in res_a.per_user if m == f"Recall@{k_ret}")
    print(f"Sanity check: same items per user in {names[0]} and {names[1]}: "
          f"{'PASS' if same_sets else 'FAIL'}; "
          f"Recall@{k_ret} identical per user: {'PASS' if same_r else 'FAIL'}")
    if not (same_sets and same_r):
        raise SystemExit("STOP: re-ranking changed the candidate sets.")


def criterion_4(diff: pd.DataFrame, k: int, where: str = "validation") -> dict:
    d = diff[diff["metric"] == f"NDCG@{k}"].set_index("slice")
    up = bool(d.loc["all", "ci_lo"] > 0)
    cold_drop = bool(d.loc["cold", "ci_hi"] < 0)
    holds = up and not cold_drop
    print(f"\nCriterion 4 (docs/evaluation.md) on {where}: overall NDCG@{k} paired CI "
          f"[{d.loc['all', 'ci_lo']:+.4f}, {d.loc['all', 'ci_hi']:+.4f}] is "
          f"{'above 0' if up else 'NOT above 0'}; cold NDCG@{k} paired CI "
          f"[{d.loc['cold', 'ci_lo']:+.4f}, {d.loc['cold', 'ci_hi']:+.4f}] "
          f"{'clearly drops' if cold_drop else 'does not clearly drop'}. "
          f"Criterion 4 {'HOLDS' if holds else 'DOES NOT HOLD'}.")
    if cold_drop:
        print(f"WARNING: the ranker clearly lowers cold NDCG@{k} (paired CI below 0).")
    return {"overall_up": up, "cold_drop": cold_drop, "holds": holds}


# ---------------------------------------------------------------------- outputs
def plot_importance(fi: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    f = fi.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(f["feature"], f["share"], color="#4C72B0")
    ax.set_xlabel("share of total gain")
    ax.set_title("XGBoost ranker: gain per feature (trained on T0)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def val_table(table, diff, beyond) -> pd.DataFrame:
    """results_table rows + B-minus-A paired diff (on B rows) + top-10 beyond accuracy (all rows)."""
    out = table.copy()
    for m in rb.METRICS:
        d = diff[diff["metric"] == m].set_index("slice")
        for col, src in ((f"{m}_diff", "mean_diff"), (f"{m}_diff_lo", "ci_lo"),
                         (f"{m}_diff_hi", "ci_hi")):
            out[col] = [d.loc[s, src] if mod == STAGE_B else np.nan
                        for mod, s in zip(out["model"], out["slice"])]
    for key in ("diversity", "distinct_leaf", "cold_share", "coverage"):
        out[key] = [beyond[mod][key] if s == "all" else np.nan
                    for mod, s in zip(out["model"], out["slice"])]
    return out


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
        tuning_csv="auto", expect_t0=EXPECTED_T0, reports: str = "reports") -> dict:
    """tuning_csv: tuning table path, 'auto' to look for it, None to skip (tests).
    expect_t0: (kept, total) T0 users to insist on, None to skip (tests)."""
    art, rep = Path(artifacts), Path(reports)
    cand_p = candidate_paths(art)
    cfg = tw.load_final(final_path, cfg)
    set_seed(cfg["seed"])
    k_ret, k = cfg["eval"]["k_retrieval"], cfg["eval"]["k_rank"]
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    content = {w: load_content(feats, w) for w in ("T0", "T1")}
    for w in ("T0", "T1"):
        check_inputs(items, content[w], item_index, w)
    category_check(items)
    print(f"ranker settings: {cfg['ranker']['params']}, seed {cfg['seed']}")

    # ------------------------------------------------------------ training on T0
    print(f"\n=== Training: T0 candidates, features as of {eda.to_date(cutoffs['T0'])} ===")
    train = training_table(inter, items, pd.read_parquet(cand_p["T0"]), cutoffs, item_index,
                           content["T0"], cfg, expect_t0)
    check_features(train, "T0")
    model, info = train_ranker(train, cfg)
    print(f"Train users {info['train_users']:,}, hold-out users {info['holdout_users']:,}. "
          f"Best iteration: {info['best_iteration']} (0-based).")
    print(f"Hold-out NDCG@{k} inside the candidate lists (users with a positive there only; not "
          f"comparable to full-catalog numbers): Two-Tower order "
          f"{info[f'holdout_ndcg@{k}_two_tower']:.4f}, ranker {info[f'holdout_ndcg@{k}_ranker']:.4f}")
    del train
    model.save_model(art / "ranker_val.json")
    meta = {"feature_names": list(FEATURE_COLS), "params": cfg["ranker"]["params"],
            "seed": cfg["seed"], **{key: v for key, v in info.items() if not key.endswith("_ids")}}
    (art / "ranker_val_features.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {art / 'ranker_val.json'} and {art / 'ranker_val_features.json'}")

    # ------------------------------------------------------------ validation on T1
    print(f"\n=== Validation: T1 candidates, features as of {eda.to_date(cutoffs['T1'])} ===")
    prep = rp.prepare_window(inter, items, item_index, cutoffs, "validation", cfg)
    vt = validation_table(inter, items, pd.read_parquet(cand_p["T1"]), cutoffs, item_index,
                          content["T1"])
    check_features(vt, "T1")
    ranked = rerank_candidates(model, vt)
    del vt
    n_catalog = len(split.eligible_catalog(items, cutoffs, "validation"))
    recs, results = {}, {}
    for stage, col in ((STAGE_A, "tt_rank"), (STAGE_B, "ranker_rank")):
        recs[stage] = to_recs(ranked, col, prep["user_ids"], item_index, k_ret)
        res = evaluate(recs[stage], prep["targets"], prep["slice_of_item"], cfg,
                       user_ids=prep["user_ids"])
        results[stage] = {"res": res, "cutoff": prep["cutoff"],
                          "beyond": beyond_accuracy(recs[stage], "T1", prep["cold_mask"],
                                                    n_catalog, k=k, features_dir=feats)}
    print(f"Validation users: {len(prep['user_ids']):,} "
          f"({ranked['user_id'].nunique():,} with candidates).")
    check_same_items(recs[STAGE_A], recs[STAGE_B], results[STAGE_A]["res"],
                     results[STAGE_B]["res"], k_ret)
    out_csv = rep / "val_ranker.csv"
    table = rb.report(results, [(STAGE_B, STAGE_A)], str(out_csv))
    if tuning_csv is not None:
        ck = Path(cfg["final"]["t1_checkpoint"]).parent.name
        check_stage_a(table, tw.find_tuning_csv(art) if tuning_csv == "auto" else Path(tuning_csv),
                      ck)
    diff = compare(results[STAGE_B]["res"], results[STAGE_A]["res"])
    crit = criterion_4(diff, k)

    fi = feature_importance(model)
    retrieval_share = float(fi.loc[fi["feature"].isin(["tt_score", "rank"]), "share"].sum())
    print("\nFeature importance (share of total gain):")
    print(fi.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if retrieval_share > GAIN_WARN:
        print(f"WARNING: tt_score and rank give {retrieval_share:.1%} of the total gain "
              f"(> {GAIN_WARN:.0%}); the ranker mostly copies the Two-Tower order.")

    # ------------------------------------------------------------ save
    val_table(table, diff, {m: r["beyond"] for m, r in results.items()}).to_csv(out_csv,
                                                                               index=False)
    fi.to_csv(rep / "ranker_importance.csv", index=False)
    plot_importance(fi, rep / "figures" / "ranker_importance.png")
    ranked.to_parquet(art / "ranked_T1.parquet", index=False)
    for p in (out_csv, rep / "ranker_importance.csv", rep / "figures" / "ranker_importance.png",
              art / "ranked_T1.parquet"):
        print(f"Saved {p}")
    return {"info": info, "table": table, "diff": diff, "importance": fi, "ranked": ranked,
            "criterion_4": crit, "retrieval_gain_share": retrieval_share}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the XGBoost ranker (T0), score it on "
                                             "validation (T1).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts)
