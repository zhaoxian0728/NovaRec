"""Version 2, step 2a: does "people who liked this also liked" help the ranker?

Usage:  python scripts/ranking/compare_cooccurrence.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files step 1b saved. No GPU and no Two-Tower training.

Plain words
-----------
* co-occurrence = two products are linked if the same people liked both (models/cooccurrence.py).
* clue = a feature: one number about a person and a product that the ranker may use.
* Only one thing changes: the ranker gets three new clues (COOC_COLS). The 100 candidates, the 13 old
  clues and the ranker settings stay the same.
* Brand-new products have no likes yet, so their new clues are always 0.
* Runs: two_tower (the plain Two-Tower order), version_1, topk_100 (13 clues) and cooc_100 (13 + 3).
* seed = the number that starts the random choices in training. Training again with other seeds shows
  how much of a difference is luck.

Steps: (A) load and check version 1 and the step 1b files, (B) add the new clues, (C) train and score,
(D) compare, (E) decide (keep_new_clues), (F) information only: could this also find new candidates?
Outputs: {reports}/cooccurrence.csv, cooccurrence_seeds.csv, cooccurrence_source.csv and, in
{artifacts}/v2/step2a/, the cooc ranker, its first 100 products per person and
cooccurrence_choice.json.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import split
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.models.cooccurrence import COOC_COLS, CoOccurrence
from novarec.ranking.average import average_candidates
from novarec.ranking.features import FEATURE_COLS
from novarec.ranking.xgb_ranker import feature_importance, rerank_candidates, train_ranker
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from scripts.ranking import run_ranker as rr
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import train_windows as tw

WINDOW, CUT, VERSION_1, TWO_TOWER = cl.WINDOW, cl.CUT, cl.VERSION_1, pm.TWO_TOWER
SAVED, SCORE_TOL = pm.SAVED, pm.SCORE_TOL
ALL_COLS = (*FEATURE_COLS, *COOC_COLS)


def cooc_run(n: int) -> str:
    return f"cooc_{n}"


# ---------------------------------------------------------------------- A. settings and files
def check_settings(cfg: dict) -> None:
    v2, s2a, first = cfg["v2"], cfg["v2"]["step2a"], cfg["ranker"]["n_candidates"]
    seeds = s2a["ranker_seeds"]
    if seeds[0] != cfg["seed"] or len(set(seeds)) != len(seeds):
        raise ValueError(f"v2.step2a.ranker_seeds must start with seed ({cfg['seed']}) and must not "
                         f"repeat a seed, got {seeds}")
    if not 1 <= s2a["min_better_seeds"] <= len(seeds):
        raise ValueError(f"v2.step2a.min_better_seeds must be between 1 and {len(seeds)}")
    saved = v2["step1b"]["list_sizes"]
    if first not in saved or first not in v2["list_sizes"] or max(v2["list_sizes"]) > max(saved):
        raise ValueError(f"v2.list_sizes and v2.step1b.list_sizes must both contain {first}, and "
                         f"step 1b must have saved lists of at least {max(v2['list_sizes'])}")


@contextlib.contextmanager
def called_step(step: str, needs: str = "step 1b"):
    """The checks of step 1c are used again here; their stop message should name this step."""
    try:
        yield
    except SystemExit as e:
        raise SystemExit(str(e).replace("Step 1c needs the files of step 1b",
                                        f"Step {step} needs the files of {needs}")) from e


def load_step_1b(interim: str, artifacts: str, cfg: dict, published, expect_users,
                 out_reports: Path, step: str = "2a") -> dict:
    """Section A: the data, version 1 and the step 1b files, all checked, for the choose group.

    Adds to what load_and_check returns: t0_path, parts and tt (the T1 part files and the Two-Tower
    products), saved and saved_result (the step 1b list of version 1's length and its scores)."""
    v2, v2_dir = cfg["v2"], Path(artifacts) / cfg["v2"]["artifacts_subdir"]
    s1b, k, k_ret = v2["step1b"], cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"]
    n, n_max, old_dir = cfg["ranker"]["n_candidates"], max(s1b["list_sizes"]), v2_dir / "step1b"
    loaded = cl.load_and_check(interim, artifacts, cfg, published, expect_users)
    out = {x: loaded[x] for x in ("data", "prep", "v1_recs", "v1_tt")}
    del loaded                                           # from here on: the choose group only
    users, t0_path = out["prep"]["user_ids"], old_dir / "candidates_T0.parquet"
    with called_step(step):
        if not pm.full_lists(pm.read_candidates(t0_path), n_max):
            raise pm.stop(t0_path, f"the ranks do not run from 1 to {n_max} for every person")
        parts, tt = pm.check_parts(old_dir / "candidates_T1", users, s1b["users_per_chunk"], n_max,
                                   out["data"]["common"]["item_index"], max(n_max, k_ret))
        saved = pm.read_top100(old_dir / f"top100_{n}.npz", users)
        saved_result = cl.quiet_evaluate(saved, out["prep"], cfg)
        pm.check_saved_scores({pm.topk_run(n): saved_result}, [n], [v2_dir / "reports", out_reports],
                              k)
    print(f"All step 1b files are fine: {len(parts)} part files, {len(users):,} people.")
    return {**out, "t0_path": t0_path, "parts": parts, "tt": tt, "saved": saved,
            "saved_result": saved_result}


# ---------------------------------------------------------------------- B. the new clues
def fit_cooccurrence(data: dict, window: str, cfg: dict) -> CoOccurrence:
    s = cfg["v2"]["step2a"]
    model = CoOccurrence(s["max_likes_per_user"], s["shrink"], s["users_per_block"])
    return model.fit(data["inter"], data["items"], window=window, **data["common"])


def add_clues(table: pd.DataFrame, model: CoOccurrence) -> pd.DataFrame:
    """The same table with the three new columns right after the 13 old ones."""
    clues = model.features(table["user_id"], table["item_id"])
    at = table.columns.get_loc(FEATURE_COLS[-1]) + 1
    for j, col in enumerate(COOC_COLS):
        table.insert(at + j, col, clues[col].to_numpy())
    return table


def signal_table(table: pd.DataFrame) -> pd.DataFrame:
    """Do correct candidates have higher clues than wrong ones? One row for each kind."""
    rows = []
    for name, y in (("correct", 1), ("wrong", 0)):
        t = table[table["y"] == y]
        rows.append({"candidates": name, "rows": len(t),
                     "share_with_link": float((t["cooc_people"] > 0).mean()),
                     **{f"mean_{c}": float(t[c].astype(np.float64).mean()) for c in COOC_COLS}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- C. train and score
def train_pairs(table: pd.DataFrame, n: int, cfg: dict, seeds=None) -> tuple[dict, list[dict]]:
    """Two rankers per seed (default: the seeds of step 2a): without and with the new clues.

    Returns ({(run, seed): (ranker, its columns)}, hold-out rows of the first seed). The seed also
    chooses the hold-out people, so both rankers of a pair use the same ones."""
    k, seeds = cfg["eval"]["k_rank"], seeds or cfg["v2"]["step2a"]["ranker_seeds"]
    rankers, holdout = {}, []
    for seed in seeds:
        best = {}
        for run, cols in ((pm.topk_run(n), FEATURE_COLS), (cooc_run(n), ALL_COLS)):
            model, info = train_ranker(table, dict(cfg, seed=seed), feature_cols=cols)
            rankers[(run, seed)] = (model, cols)
            best[run] = info["best_iteration"]
            if seed == seeds[0]:
                holdout.append({"run": run, "holdout_users": info["holdout_users"],
                                "two_tower": info[f"holdout_ndcg@{k}_two_tower"],
                                "ranker": info[f"holdout_ndcg@{k}_ranker"]})
        print(f"Seed {seed}: best iteration (0-based) "
              + ", ".join(f"{run} {b}" for run, b in best.items()) + ".")
    return rankers, holdout


def t1_table(data: dict, cooc: CoOccurrence, source, n: int, first: bool,
             more_clues=None) -> pd.DataFrame:
    """The clues of one block of people as of T1. source: a candidate file or table. first: also print
    and check the 13 old clues. more_clues: a function that adds columns to a table (step 3b)."""
    cands, common = cl.as_candidates(source), data["common"]
    table = rr.validation_table(data["inter"], data["items"], cands[cands["rank"] <= n],
                                common["cutoffs"], common["item_index"], data["content"][CUT])
    del cands
    if first:
        rr.check_features(table, f"{CUT}, list of {n}, first part")
    table = add_clues(table, cooc)
    return table if more_clues is None else more_clues(table)


def score_all(rankers: dict, data: dict, cooc: CoOccurrence, parts: list, n: int,
              width: int, averages: dict | None = None, more_clues=None) -> dict:
    """{(run, seed): [n_users, width] ranked item indices}. Each T1 table is built only once.

    averages: {name: keys of rankers with the same columns}. Adds {name: their averaged ranking}.
    parts: [(candidate file or table, its users)]. more_clues: a function that adds columns to a table
    (step 3b)."""
    index, averages = data["common"]["item_index"], averages or {}
    out = {key: [] for key in (*rankers, *averages)}
    for j, (source, users) in enumerate(parts):
        table = t1_table(data, cooc, source, n, j == 0, more_clues)
        for key, (model, cols) in rankers.items():
            ranked = rerank_candidates(model, table, feature_cols=cols)
            out[key].append(rr.to_recs(ranked, "ranker_rank", users, index, width))
        for name, keys in averages.items():
            ranked = average_candidates([rankers[key][0] for key in keys], table,
                                        feature_cols=rankers[keys[0]][1])
            out[name].append(rr.to_recs(ranked, "ranker_rank", users, index, width))
        del table
    return {key: np.vstack(x) for key, x in out.items()}


def ndcg(result, group: str, k: int) -> float:
    t = result.table
    return float(t.loc[(t["slice"] == group) & (t["metric"] == f"NDCG@{k}"), "mean"].iloc[0])


def check_same_as_saved(new: np.ndarray, saved: np.ndarray, new_result, saved_result, run: str,
                        k: int, step: str = "1b") -> int:
    """The new ranker must repeat the list that `step` saved. Returns the people who differ."""
    differ = int((new[:, :SAVED] != saved).any(axis=1).sum())
    print(f"\nSafety check: the new {run} ranker against the list step {step} saved.")
    if differ == 0:
        print(f"  Exactly the same list for all {len(saved):,} people.\n  PASS")
        return 0
    got, exp = ndcg(new_result, "all", k), ndcg(saved_result, "all", k)
    print(f"  {differ:,} of {len(saved):,} people have a different list. Overall NDCG@{k}: expected "
          f"{exp:.6f}, actual {got:.6f}. Allowed difference: {SCORE_TOL:g}")
    if not abs(got - exp) <= SCORE_TOL:
        raise SystemExit(f"STOP: the new {run} ranker does not repeat the step {step} result, so the "
                         f"new clues cannot be judged fairly. Nothing was saved. Check that the XGBoost "
                         f"version ({xgboost.__version__}) and the data are the same as in step {step}.")
    print("  PASS (small differences only)")
    return differ


# ---------------------------------------------------------------------- D. compare
def seed_table(results: dict, seeds: list[int], n: int, k: int) -> pd.DataFrame:
    """One row per seed: overall and cold NDCG@k without and with the new clues."""
    rows = []
    for seed in seeds:
        row = {"seed": seed}
        for name, group in (("overall", "all"), ("cold", "cold")):
            old, new = (ndcg(results[(run, seed)], group, k)
                        for run in (pm.topk_run(n), cooc_run(n)))
            row |= {f"{name}_without": old, f"{name}_with": new, f"{name}_diff": new - old}
        rows.append(row)
    return pd.DataFrame(rows)


def print_holdout(rows: list[dict], k: int) -> None:
    print(f"\n=== NDCG@{k} on the rankers' own hold-out people (T0 window) ===")
    show = pd.DataFrame(rows)
    show.columns = ["run", "hold-out people", "Two-Tower order", "ranker"]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("Be careful: these people also decide when training stops, so both rankers look a little "
          "too good here. Do not compare these numbers with the T1 results.")
    if any(r["holdout_users"] < UNSTABLE_BELOW for r in rows):
        print(f"UNSTABLE: fewer than {UNSTABLE_BELOW:,} people, so small gaps may be chance.")


# ---------------------------------------------------------------------- E. decision
def keep_new_clues(diffs: pd.DataFrame, seeds: pd.DataFrame, min_better: int, n: int,
                   k: int) -> tuple[str, list[str]]:
    """The decision rule. Returns (run, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi. seeds: from seed_table.
    The new clues stay only if (1) overall NDCG@k is clearly higher than BOTH version_1 and the ranker
    without them, (2) cold NDCG@k is not clearly lower than either, and (3) with the same seed,
    overall NDCG@k is higher for at least min_better seeds. The confidence intervals cover luck in
    which people we picked, rule 3 covers luck in training. A missing number (NaN) never passes.
    """
    new, old = cooc_run(n), pm.topk_run(n)
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    ci_ok, notes = cl.passes_against(d, new, (VERSION_1, old))
    better = int((seeds["overall_diff"] > 0).sum())
    seeds_ok = better >= min_better
    why = [f"Confidence intervals: {'PASS' if ci_ok else 'FAIL'}. NDCG@{k} {'; '.join(notes)}.",
           (f"Training luck: {'PASS' if seeds_ok else 'FAIL'}. With the new clues, overall NDCG@{k} "
            f"is higher for {better} of {len(seeds)} seeds (at least {min_better} needed).")]
    if ci_ok and seeds_ok:
        return new, [*why, "Both passed, so the new clues stay."]
    return old, [*why, f"Not everything passed, so {old} (without the new clues) stays."]


# ---------------------------------------------------------------------- F. a source of candidates?
def source_table(tt: np.ndarray, cooc: np.ndarray, prep: dict, cfg: dict,
                 n_users: dict) -> pd.DataFrame:
    """kind "alone": what co-occurrence finds alone. kind "mix": Two-Tower lists with a share of it."""
    v2, rows = cfg["v2"], []
    for n in v2["list_sizes"]:
        for g, (found, missed) in cl.top_k_counts(cooc, tt, prep, n, n).items():
            users = n_users.get(g, 0)
            rows.append({"kind": "alone", "list_size": n, "item_group": g, "user_group": "choose",
                         "n_users": users, "unstable": users < UNSTABLE_BELOW,
                         "correct_found": found, "correct_not_in_two_tower": missed})
    shares = dict(cfg, v2=dict(v2, knn_shares=[0.0, v2["step2a"]["mix_share"]]))
    mix = cm.score_mixes(tt, cooc, prep, shares).rename(columns={"knn_share": "cooc_share"})
    t = pd.concat([pd.DataFrame(rows), mix.assign(kind="mix")], ignore_index=True)
    return t[["kind", *mix.columns]]


def print_source(table: pd.DataFrame) -> None:
    alone = table[(table["kind"] == "alone") & table["item_group"].isin(["all", "cold"])]
    print("Correct products that co-occurrence finds alone:")
    for n, t in alone.groupby("list_size"):
        t = t.set_index("item_group")
        print(f"  top {n}: {t.loc['all', 'correct_found']:,}, and the Two-Tower misses "
              f"{t.loc['all', 'correct_not_in_two_tower']:,} of them at the same length "
              f"({t.loc['cold', 'correct_found']:,} of the {t.loc['all', 'correct_found']:,} are "
              f"brand-new)")
    print("\nLists with a share from co-occurrence. The difference is against 0%, same length:")
    mix = table[table["kind"] == "mix"]
    print(pd.DataFrame({
        "list size": mix["list_size"], "co-occurrence": mix["cooc_share"].map("{:.0%}".format),
        "items": mix["item_group"], "users": mix["n_users"].map("{:,}".format),
        "Recall [95% CI]": [f"{r.recall:.4f} [{r.recall_lo:.4f}, {r.recall_hi:.4f}]"
                            for r in mix.itertuples()],
        "difference [95% CI]": [f"{r.diff:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}]"
                                for r in mix.itertuples()],
        "correct found": mix["correct_found"].map("{:,}".format)}).to_string(index=False))
    weak = mix.loc[mix["unstable"], "item_group"].unique()
    if len(weak):
        print(f"UNSTABLE (fewer than {UNSTABLE_BELOW:,} users): {', '.join(weak)}")


def source_verdict(table: pd.DataFrame, n: int) -> str:
    """Is overall Recall@n of the mixed list clearly higher (95% CI above 0) at version 1's length?"""
    r = table[(table["kind"] == "mix") & (table["list_size"] == n) & (table["cooc_share"] > 0)
              & (table["item_group"] == "all")].iloc[0]
    return "Worth testing as a source" if r["diff_lo"] > 0 else "Not worth testing as a source"


# ---------------------------------------------------------------------- summary
def print_summary(results: dict, counts: dict, seeds: pd.DataFrame, pick: str, n: int, k: int,
                  verdict: str) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We looked at the final top {k} of {results[VERSION_1].n_users['all']:,} people.")
    for name in results:
        print(f"- {name}: {counts[name]['all'][0]:,} correct products reached the top {k}.")
    print(f"- We trained with {len(seeds)} different seeds. The new clues gave a better top {k} for "
          f"{int((seeds['overall_diff'] > 0).sum())} of them.")
    if pick == cooc_run(n):
        print(f"- Pick: {pick}. The three new clues make the top {k} clearly better, and brand-new "
              f"products are not clearly worse.")
    else:
        print(f"- Pick: {pick}. The three new clues did not make the top {k} reliably better, so we "
              f"leave them out.")
    print(f"- For later, and not part of the pick: co-occurrence is \"{verdict.lower()}\" of new "
          f"candidates.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS) -> dict:
    """published: folder with the version 1 tables. published, expect_users: None skips that version 1
    check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, s2a, n = cfg["v2"], cfg["v2"]["step2a"], cfg["ranker"]["n_candidates"]
    k, k_ret = cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"]
    topk, cooc_name, first_seed = pm.topk_run(n), cooc_run(n), s2a["ranker_seeds"][0]
    out_dir = Path(artifacts) / v2["artifacts_subdir"] / "step2a"
    out_reports = Path(reports or v2["reports_dir"])
    set_seed(cfg["seed"])

    loaded = load_step_1b(interim, artifacts, cfg, published, expect_users, out_reports)
    data, prep, v1_recs, v1_tt, tt = (loaded[x] for x in ("data", "prep", "v1_recs", "v1_tt", "tt"))
    users, common = prep["user_ids"], data["common"]

    print("\n=== B. The new clues ===")
    table = cl.t0_table(data, loaded["t0_path"], n, cfg)
    table = add_clues(table, fit_cooccurrence(data, "T0", cfg))
    signal = signal_table(table)
    print("\nDo the clues carry a signal? T0 candidates, before any training:")
    print(signal.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("The clues can help if the numbers for correct candidates are higher than for wrong ones.")

    print(f"\n=== C. Train and score (XGBoost {xgboost.__version__}, CPU) ===")
    rankers, holdout = train_pairs(table, n, cfg)
    del table
    cooc = fit_cooccurrence(data, CUT, cfg)
    scored = score_all(rankers, data, cooc, loaded["parts"], n, max(n, k_ret))
    by_seed = {key: cl.quiet_evaluate(r, prep, cfg) for key, r in scored.items()}
    old_key, new_key = (topk, first_seed), (cooc_name, first_seed)
    differ = check_same_as_saved(scored[old_key], loaded["saved"], by_seed[old_key],
                                 loaded["saved_result"], topk, k)
    out_dir.mkdir(parents=True, exist_ok=True)           # nothing is saved before this line
    ranker = rankers[new_key][0]
    ranker.save_model(out_dir / f"ranker_{cooc_name}.json")
    # recs = positions in artifacts/features/item_index.json, -1 = no product
    np.savez_compressed(out_dir / f"top100_{cooc_name}.npz", user_ids=np.array(users, dtype=str),
                        recs=scored[new_key][:, :SAVED].astype(np.int32))

    print("\n=== D. Compare ===")
    recs = {TWO_TOWER: tt[:, :k_ret], VERSION_1: v1_recs, topk: scored[old_key],
            cooc_name: scored[new_key]}
    results = {TWO_TOWER: cl.quiet_evaluate(recs[TWO_TOWER], prep, cfg),
               VERSION_1: cl.quiet_evaluate(v1_recs, prep, cfg), topk: by_seed[old_key],
               cooc_name: by_seed[new_key]}
    n_catalog = len(split.eligible_catalog(data["items"], common["cutoffs"], WINDOW))
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=common["features_dir"])
              for name, r in recs.items()}
    counts = {name: cl.top_k_counts(r, v1_tt if name == VERSION_1 else tt, prep, k, n)
              for name, r in recs.items()}
    diffs = cl.difference_table(results, [(cooc_name, VERSION_1), (cooc_name, topk)])
    cl.print_comparison(results, diffs, counts, beyond, k, n)
    print_holdout(holdout, k)
    fi = feature_importance(ranker, feature_cols=ALL_COLS)
    print(f"\n=== Feature importance, {cooc_name} (share of total gain) ===")
    print(fi.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    seeds = seed_table(by_seed, s2a["ranker_seeds"], n, k)
    print(f"\n=== NDCG@{k} without and with the new clues, one row per seed ===")
    print(seeds.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\n=== E. Decision rule ===")
    pick, why = keep_new_clues(diffs, seeds, s2a["min_better_seeds"], n, k)
    print("\n".join([*why, f"Pick: {pick}."]))

    print("\n=== F. Information only: could co-occurrence also find new candidates? ===")
    print("This part never changes the pick.")
    extra = cooc.recommend(users, max(v2["list_sizes"]), prep["seen"])
    source = source_table(tt, extra, prep, cfg, results[VERSION_1].n_users)
    print_source(source)
    verdict = source_verdict(source, n)
    print(f"\n{verdict}")

    choice = {"pick": pick, "why": why, "source_verdict": verdict, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "ranker_params": cfg["ranker"]["params"], "features": list(ALL_COLS),
              "signal": signal.to_dict("records"), "holdout": holdout,
              "feature_importance": dict(zip(fi["feature"], fi["share"].astype(float))),
              "people_with_another_topk_list": differ, "seed": cfg["seed"],
              "xgboost_version": xgboost.__version__, "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "cooccurrence.csv", out_reports / "cooccurrence_seeds.csv",
           out_reports / "cooccurrence_source.csv", out_dir / "cooccurrence_choice.json"]
    long = cl.long_table(results, diffs, counts, beyond, k, n)
    for path, t in zip(out, (long, seeds, source)):
        t.to_csv(path, index=False)
    out[3].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(results, counts, seeds, pick, n, k, verdict)
    return {"table": long, "seeds": seeds, "source": source, "choice": choice, "recs": recs,
            "extra": extra, "tt": tt, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Co-occurrence clues for the ranker (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
