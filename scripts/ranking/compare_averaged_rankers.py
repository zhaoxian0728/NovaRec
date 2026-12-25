"""Version 2, step 2b: do the new clues help when training luck is averaged out?

Usage:  python scripts/ranking/compare_averaged_rankers.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files steps 1b and 2a saved. No GPU and no Two-Tower
training.

Plain words
-----------
* seed = the number that starts the random choices in training. It also picks the hold-out people, who
  decide when training stops. In step 2a the seed alone moved the score as much as the gains we look
  for, so one ranker per idea is too noisy.
* averaged ranker = 10 rankers with 10 seeds. Their scores are averaged into one ranking
  (ranking/average.py), so most of the luck cancels out.
* clue = a feature. The three co-occurrence clues are the ones of step 2a.
* Runs: two_tower (the plain Two-Tower order), version_1, topk_100 and cooc_100 (the single rankers
  saved by steps 1b and 2a, without and with the clues), avg_topk_100 and avg_cooc_100 (10 rankers
  each, without and with the clues). The 100 candidates and the ranker settings are always the same.

The seeds (v2.step2b.ranker_seeds) and the rule (pick_average) were fixed before any result was seen.
Never replace a seed, add seeds or change the rule afterwards.

Steps: (A) load and check version 1 and the files of steps 1b and 2a, (B) train, (C) score, check that
the seed of version 1 repeats the saved lists, save, (D) compare, (E) decide.
Outputs: {reports}/averaged_rankers.csv, averaged_rankers_seeds.csv and, in {artifacts}/v2/step2b/,
all rankers, the first 100 products per person of both averages and averaged_rankers_choice.json.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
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
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import train_windows as tw

WINDOW, CUT, VERSION_1, TWO_TOWER = cc.WINDOW, cc.CUT, cc.VERSION_1, cc.TWO_TOWER


def avg_run(run: str) -> str:
    return f"avg_{run}"


# ---------------------------------------------------------------------- A. settings
def check_settings(cfg: dict) -> None:
    cc.check_settings(cfg)                               # the clue settings and the saved lists
    seeds, old = cfg["v2"]["step2b"]["ranker_seeds"], cfg["v2"]["step2a"]["ranker_seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or set(seeds) & set(old):
        raise ValueError(f"v2.step2b.ranker_seeds needs at least 2 seeds, without repeats and without "
                         f"the seeds of step 2a ({old}), got {seeds}")


# ---------------------------------------------------------------------- C. trees
def trees_used(model) -> int:
    """Trees that count in a score: up to the best iteration (0-based), not those trained after it."""
    return int(model.best_iteration) + 1


# ---------------------------------------------------------------------- D. compare
def pairs_to_compare(n: int) -> list[tuple[str, str]]:
    old, new = avg_run(pm.topk_run(n)), avg_run(cc.cooc_run(n))
    return [(new, old), (new, VERSION_1), (old, VERSION_1), (new, pm.topk_run(n)),
            (old, pm.topk_run(n))]


def with_average_and_std(seeds: pd.DataFrame) -> pd.DataFrame:
    """The seed table plus two rows: the average and the (sample) standard deviation per column."""
    numbers = seeds.drop(columns="seed")
    extra = pd.DataFrame([{"seed": "average", **numbers.mean()}, {"seed": "std", **numbers.std()}])
    return pd.concat([seeds.astype({"seed": object}), extra], ignore_index=True)


# ---------------------------------------------------------------------- E. decision
def pick_average(diffs: pd.DataFrame, n: int, k: int) -> tuple[str, list[str]]:
    """The decision rule. Returns (run, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi.
    A run passes against another one if its overall NDCG@k is clearly higher (95% CI above 0) and its
    cold NDCG@k is not clearly lower (95% CI not fully below 0).
    1. avg_cooc if it passes against BOTH version_1 and avg_topk.
    2. Otherwise avg_topk if it passes against version_1.
    3. Otherwise topk, the single ranker we have.
    A missing number (NaN) never passes. topk is not part of the rule: it is one seed of the recipe
    that avg_topk averages.
    """
    single = pm.topk_run(n)
    old, new = avg_run(single), avg_run(cc.cooc_run(n))
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    passed, why = [], []
    for run, others in ((new, (VERSION_1, old)), (old, (VERSION_1,))):
        ok, notes = cl.passes_against(d, run, others)
        why.append(f"{run}: {'PASS' if ok else 'FAIL'}. NDCG@{k} {'; '.join(notes)}.")
        if ok:
            passed.append(run)
    if new in passed:
        return new, [*why, f"{new} passed against both, so it wins: averaging and the new clues stay."]
    if old in passed:
        return old, [*why, f"Only {old} passed, so we average, but leave the new clues out."]
    return single, [*why, f"Neither average passed, so {single} (one ranker, no new clues) stays."]


def against_single(diffs: pd.DataFrame, n: int, k: int) -> list[str]:
    """Both averages against the saved single ranker, in plain words. Information only."""
    single = pm.topk_run(n)
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    return [f"{run} {cl.passes_against(d, run, (single,))[1][0]}."
            for run in (avg_run(cc.cooc_run(n)), avg_run(single))]


# ---------------------------------------------------------------------- summary
def print_summary(results: dict, counts: dict, better: int, n_seeds: int, trees: dict, pick: str,
                  n: int, k: int) -> None:
    single = pm.topk_run(n)
    old, new = avg_run(single), avg_run(cc.cooc_run(n))
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We looked at the final top {k} of {results[VERSION_1].n_users['all']:,} people.")
    for name in results:
        print(f"- {name}: {counts[name]['all'][0]:,} correct products reached the top {k}.")
    print(f"- With the same seed, the new clues gave a better top {k} for {better} of {n_seeds} seeds.")
    if pick == new:
        print(f"- Pick: {pick}. With training luck averaged out, the new clues make the top {k} "
              f"clearly better, and brand-new products are not clearly worse.")
    elif pick == old:
        print(f"- Pick: {pick}. Averaging {n_seeds} rankers is clearly better than version 1. The new "
              f"clues did not pass the rule, so we leave them out.")
    else:
        print(f"- Pick: {pick}. Neither average passed the rule, so nothing changes.")
    print(f"- Price: an average must score every product with all its trees ({old}: {trees[old]:,}, "
          f"{new}: {trees[new]:,}), so the API would be slower than with one ranker.")
    print("- Be careful: this is the second look at the same people (step 2a was the first), so a good "
          "result may partly be luck. The check group has to confirm it at the end of version 2.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS) -> dict:
    """published: folder with the version 1 tables. published, expect_users: None skips that version 1
    check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, seeds, n = cfg["v2"], cfg["v2"]["step2b"]["ranker_seeds"], cfg["ranker"]["n_candidates"]
    k, k_ret, first_seed = cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"], cfg["seed"]
    topk, cooc_name = pm.topk_run(n), cc.cooc_run(n)
    v2_dir = Path(artifacts) / v2["artifacts_subdir"]
    out_dir, out_reports = v2_dir / "step2b", Path(reports or v2["reports_dir"])
    set_seed(cfg["seed"])

    loaded = cc.load_step_1b(interim, artifacts, cfg, published, expect_users, out_reports, "2b")
    data, prep, v1_recs, v1_tt, tt = (loaded[x] for x in ("data", "prep", "v1_recs", "v1_tt", "tt"))
    users, common = prep["user_ids"], data["common"]
    with cc.called_step("2b", "steps 1b and 2a"):
        saved_cooc = pm.read_top100(v2_dir / "step2a" / f"top100_{cooc_name}.npz", users)
    print(f"The step 2a list of {cooc_name} is there, for the same people.")

    print(f"\n=== B. Train (XGBoost {xgboost.__version__}, CPU) ===")
    print(f"Seed {first_seed} is only for the safety check. The averages use the {len(seeds)} new seeds.")
    table = cl.t0_table(data, loaded["t0_path"], n, cfg)
    table = cc.add_clues(table, cc.fit_cooccurrence(data, "T0", cfg))
    rankers, _ = cc.train_pairs(table, n, cfg, seeds=[first_seed, *seeds])
    del table

    print("\n=== C. Score T1 (choose group) ===")
    averages = {avg_run(r): [(r, s) for s in seeds] for r in (topk, cooc_name)}
    scored = cc.score_all(rankers, data, cc.fit_cooccurrence(data, CUT, cfg), loaded["parts"], n,
                          max(n, k_ret), averages)
    saved = {topk: (loaded["saved"], loaded["saved_result"], "1b"),
             cooc_name: (saved_cooc, cl.quiet_evaluate(saved_cooc, prep, cfg), "2a")}
    differ = {}
    for name, (old_recs, old_result, step) in saved.items():
        new_recs = scored.pop((name, first_seed))
        differ[name] = cc.check_same_as_saved(new_recs, old_recs, cl.quiet_evaluate(
            new_recs, prep, cfg), old_result, name, k, step)
    out_dir.mkdir(parents=True, exist_ok=True)           # nothing is saved before this line
    for keys in averages.values():
        for name, seed in keys:
            rankers[(name, seed)][0].save_model(out_dir / f"ranker_{name}_seed{seed}.json")
    # recs = positions in artifacts/features/item_index.json, -1 = no product
    for name in averages:
        np.savez_compressed(out_dir / f"top100_{name}.npz", user_ids=np.array(users, dtype=str),
                            recs=scored[name][:, :pm.SAVED].astype(np.int32))

    print("\n=== D. Compare ===")
    recs = {TWO_TOWER: tt[:, :k_ret], VERSION_1: v1_recs, topk: loaded["saved"], cooc_name: saved_cooc,
            **{name: scored[name] for name in averages}}
    results = {name: saved[name][1] if name in saved else cl.quiet_evaluate(r, prep, cfg)
               for name, r in recs.items()}
    n_catalog = len(split.eligible_catalog(data["items"], common["cutoffs"], WINDOW))
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=common["features_dir"])
              for name, r in recs.items()}
    counts = {name: cl.top_k_counts(r, v1_tt if name == VERSION_1 else tt, prep, k, n)
              for name, r in recs.items()}
    diffs = cl.difference_table(results, pairs_to_compare(n))
    cl.print_comparison(results, diffs, counts, beyond, k, n)

    by_seed = {key: cl.quiet_evaluate(scored[key], prep, cfg)
               for keys in averages.values() for key in keys}
    seed_rows = cc.seed_table(by_seed, seeds, n, k)
    better = int((seed_rows["overall_diff"] > 0).sum())
    seed_rows = with_average_and_std(seed_rows)
    print(f"\n=== NDCG@{k} of the single rankers without and with the new clues, one row per seed ===")
    print(seed_rows.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"The new clues helped (overall NDCG@{k} is higher) for {better} of {len(seeds)} seeds.")
    each = {name: {str(s): trees_used(rankers[(r, s)][0]) for r, s in keys}
            for name, keys in averages.items()}
    trees = {name: sum(t.values()) for name, t in each.items()}
    print("\n=== Trees in each average (more trees make the API slower) ===")
    for name, total in trees.items():
        print(f"{name}: {total:,} trees in {len(seeds)} rankers.")

    print("\n=== E. Decision rule ===")
    pick, why = pick_average(diffs, n, k)
    print("\n".join([*why, f"Pick: {pick}."]))
    info = against_single(diffs, n, k)
    print(f"\nInformation only, not part of the rule: NDCG@{k} against the saved single ranker {topk}.")
    print("\n".join(info))

    choice = {"pick": pick, "why": why, "information_only": info, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "ranker_params": cfg["ranker"]["params"],
              "features": {avg_run(r): list(rankers[(r, seeds[0])][1]) for r in (topk, cooc_name)},
              "trees": trees, "trees_per_seed": each, "seeds_where_clues_helped": better,
              "people_with_another_list_in_safety_check": differ, "seed": cfg["seed"],
              "xgboost_version": xgboost.__version__, "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "averaged_rankers.csv", out_reports / "averaged_rankers_seeds.csv",
           out_dir / "averaged_rankers_choice.json"]
    long = cl.long_table(results, diffs, counts, beyond, k, n)
    long.to_csv(out[0], index=False)
    seed_rows.to_csv(out[1], index=False)
    out[2].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(results, counts, better, len(seeds), trees, pick, n, k)
    return {"table": long, "seeds": seed_rows, "choice": choice, "recs": recs, "scored": scored,
            "tt": tt, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Averaged rankers without and with the co-occurrence "
                                             "clues (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
