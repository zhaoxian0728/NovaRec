"""Version 2, step 5a: how much variety should the final top 10 have?

Usage:  python scripts/ranking/choose_variety.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files steps 3a and 3b saved. No GPU, and nothing is
trained.

Plain words
-----------
* MMR (rerank/mmr.py) builds the top 10 one product at a time. It avoids products that look like the
  ones already chosen.
* lambda = the setting of MMR. 1.0 means no MMR. A lower number means more variety.
* diversity = how different the products in one top 10 are (0 = all the same). It is measured with the
  old text vectors, and MMR uses the same ones, as in version 1.
* Runs: version_1 (its ranker order, no MMR), version_1_final (the complete version 1: the same with MMR
  at rerank.mmr_lambda) and v2_mmr_{lambda} (avg_mix_100, the best recipe of version 2, with MMR).

The lambdas and keep_ndcg (v2.step5a) and the rule (pick_lambda) were fixed before any result was seen.
Never change them afterwards.

Steps: (A) load and check, (B) make the ranker scores again, because step 3b saved only the order, and
check that they repeat it, (C) apply MMR, (D) compare, (E) decide. Nothing is saved before the end of D.
Outputs: {reports}/variety.csv and {artifacts}/v2/step5a/variety_choice.json. The picked lambda is not
written into a config file.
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
from novarec.eval.bootstrap import paired_bootstrap_diff
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.ranking.average import average_candidates
from novarec.ranking.text_clues import TextClues
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from scripts.ranking import compare_text_vectors as tv
from scripts.ranking import run_ranker as rr
from scripts.ranking import run_rerank as rk
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import train_windows as tw

WINDOW, CUT, VERSION_1 = cc.WINDOW, cc.CUT, cc.VERSION_1
VERSION_1_FINAL = "version_1_final"
OFF = 1.0                                                # the lambda without MMR
SAME_SETTINGS = ("step2a", "step2b", "step3a", "step3b")   # they made the rankers and their clues


def mmr_run(lam: float) -> str:
    return f"v2_mmr_{lam}"


# ---------------------------------------------------------------------- A. settings and files
def check_settings(cfg: dict) -> None:
    tv.check_settings(cfg)                               # the seeds, clue settings and text share
    s, final = cfg["v2"]["step5a"], cfg["rerank"]["mmr_lambda"]
    lams = s["lambdas"]
    if OFF not in lams or len(set(lams)) != len(lams) or not all(0 < x <= OFF for x in lams):
        raise ValueError(f"v2.step5a.lambdas must be above 0 and at most 1, without repeats and with "
                         f"1.0 (no MMR), got {lams}")
    if not 0 < s["keep_ndcg"] <= 1:
        raise ValueError(f"v2.step5a.keep_ndcg must be above 0 and at most 1, got {s['keep_ndcg']}")
    if not 0 < final <= OFF:
        raise ValueError(f"rerank.mmr_lambda must be above 0 and at most 1, got {final}")


def load_step_3b(folder: Path, cfg: dict) -> tuple[list, dict]:
    """(the saved rankers in seed order, what step 3b wrote about its choice), all checked."""
    n, seeds = cfg["ranker"]["n_candidates"], cfg["v2"]["step2b"]["ranker_seeds"]
    mix = tv.mix_run(n)
    best, path = av.avg_run(mix), folder / "text_vectors_choice.json"
    for name in (f"candidates_mix_{CUT}.parquet", f"top100_{best}.npz"):     # read after the data
        if not (folder / name).is_file():
            raise pm.stop(folder / name, "missing or unreadable")
    try:
        choice = json.loads(path.read_text())
        pick, trees = choice["pick"], choice["trees"][best]
        other = [s for s in SAME_SETTINGS if choice["settings"][s] != cfg["v2"][s]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise pm.stop(path, f"missing or unreadable ({e!r})") from e
    if pick != best:
        raise pm.stop(path, f"its pick is {pick}, but this step is only for {best}")
    if other:
        raise pm.stop(path, f"it was made with other settings than configs/v2.yaml: {', '.join(other)}")

    rankers = []
    for seed in seeds:
        path = folder / f"ranker_{mix}_seed{seed}.json"
        try:
            model = xgboost.XGBRanker()
            model.load_model(path)
            names, _ = model.get_booster().feature_names, av.trees_used(model)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise pm.stop(path, f"missing or damaged ({str(e).splitlines()[0]})") from e
        if names != list(tv.TEXT_COLS):
            raise pm.stop(path, f"it does not use the {len(tv.TEXT_COLS)} clues of step 3b")
        rankers.append(model)
    total = sum(map(av.trees_used, rankers))
    if total != trees:
        raise pm.stop(folder, f"the {len(seeds)} rankers have {total:,} trees, but step 3b had {trees:,}")
    print(f"The {len(seeds)} rankers of step 3b are there ({total:,} trees). Nothing is trained.")
    if choice.get("xgboost_version") != xgboost.__version__:
        print(f"NOTE: step 3b used XGBoost {choice.get('xgboost_version')}, this is "
              f"{xgboost.__version__}. The safety check in part B shows if that matters.")
    return rankers, choice


def read_mixed_lists(path: Path, users: list, n: int, size: int, item_index: dict) -> list:
    """The mixed lists of step 3b as [(table, its people)], in the same blocks of `size` people."""
    cands = pm.read_candidates(path)
    if not np.array_equal(cands["user_id"].to_numpy(dtype=object),
                          np.repeat(np.array(users, dtype=object), n)):
        raise pm.stop(path, f"it does not hold the people of the choose group, in order, with {n} "
                            f"products each")
    if not pm.full_lists(cands, n):
        raise pm.stop(path, f"the ranks do not run from 1 to {n} for every person")
    if cands["item_id"].map(item_index).isna().any():
        raise pm.stop(path, "it holds products that are not in item_index.json")
    return [(cands.iloc[s * n:(s + size) * n].reset_index(drop=True), users[s:s + size])
            for s in range(0, len(users), size)]


def version_1_scores(art: Path, users: list, item_index: dict, recs: np.ndarray) -> np.ndarray:
    """Version 1's ranker scores, laid out like recs (its order for the same people)."""
    ranked = cl.read_version_1(art, ["ranker_score"])
    ranked = ranked[ranked["user_id"].isin(set(users))]
    scores = rk.score_matrix(ranked, users, recs.shape[1])
    same = np.array_equal(rr.to_recs(ranked, "ranker_rank", users, item_index, recs.shape[1]), recs)
    step = np.diff(scores, axis=1)[recs[:, 1:] >= 0]
    if not same or np.isnan(scores[recs >= 0]).any() or (step > 0).any():
        raise SystemExit(f"STOP: the ranker scores in {art / 'ranked_T1.parquet'} do not fit the saved "
                         f"order. Nothing was saved. Restore the version 1 file.")
    return scores


# ---------------------------------------------------------------------- B. scores
def score_mixed_lists(data: dict, cfg: dict, vectors: np.ndarray, rankers: list, parts: list,
                      clues=None, cooc=None) -> tuple[np.ndarray, np.ndarray]:
    """(products, average scores), both [n_users, width], best product first; -1 and NaN = no product.

    Both come from the same rows of the same table, so a score always belongs to its product.
    clues, cooc: the two clue models as of T1, if they are already made (step 5c)."""
    n, index = cfg["ranker"]["n_candidates"], data["common"]["item_index"]
    width = max(n, cfg["eval"]["k_retrieval"])
    if clues is None:
        clues = TextClues(vectors, data["inter"], data["items"], window=CUT, **data["common"])
    if cooc is None:
        cooc = cc.fit_cooccurrence(data, CUT, cfg)
    recs, scores = [], []
    for j, (source, users) in enumerate(parts):
        table = cc.t1_table(data, cooc, source, n, j == 0, lambda t: tv.add_text_clues(t, clues))
        ranked = average_candidates(rankers, table, feature_cols=tv.TEXT_COLS)
        recs.append(rr.to_recs(ranked, "ranker_rank", users, index, width))
        scores.append(rk.score_matrix(ranked, users, width))
    return np.vstack(recs), np.vstack(scores)


def check_repeats_step_3b(recs: np.ndarray, saved: np.ndarray, prep: dict, cfg: dict, run: str) -> int:
    """The loaded rankers must repeat the saved order. Returns the number of people who differ."""
    try:
        return cc.check_same_as_saved(recs, saved, cl.quiet_evaluate(recs, prep, cfg),
                                      cl.quiet_evaluate(saved, prep, cfg), run,
                                      cfg["eval"]["k_rank"], "3b")
    except SystemExit as e:                              # the text of step 2a talks about new clues
        raise SystemExit(str(e).replace("the new clues cannot be judged fairly",
                                        "MMR would start from another order")) from e


# ---------------------------------------------------------------------- C. MMR
def with_mmr(recs: np.ndarray, scores: np.ndarray, content: np.ndarray, lam: float, k: int,
             seed: int) -> np.ndarray:
    """A new top k by MMR, then the other products in ranker order. Checked on 200 people."""
    top, order = rk.stage_c_order(scores, recs, content, lam, k)
    rk.check_mmr_agrees(scores, recs, content, top, lam, k, seed)
    return rk.to_items(recs, order)


# ---------------------------------------------------------------------- D. compare
def pairs_to_compare(lams: list[float]) -> list[tuple[str, str]]:
    return ([(mmr_run(x), mmr_run(OFF)) for x in lams if x != OFF]
            + [(mmr_run(x), VERSION_1_FINAL) for x in lams])


def diversity_differences(div: dict, pairs: list, cfg: dict) -> pd.DataFrame:
    """Paired differences of the diversity per person, with the columns of cl.difference_table."""
    ev, rows = cfg["eval"], []
    for a, b in pairs:
        value, lo, hi = paired_bootstrap_diff(div[a], div[b], ev["bootstrap_samples"], ev["ci_level"],
                                              cfg["seed"])
        rows.append({"item_group": "all", "metric": "diversity",
                     "n_users": int((~np.isnan(div[a] - div[b])).sum()), "value": value, "ci_lo": lo,
                     "ci_hi": hi, "run": a, "against": b})
    return pd.DataFrame(rows)


def lambda_rows(lams: list[float], results: dict, beyond: dict, diffs: pd.DataFrame, k: int) -> list:
    """What the decision rule needs to know, one dict per lambda, plus the cold NDCG@k."""
    d = diffs[(diffs["metric"] == "diversity") & (diffs["against"] == mmr_run(OFF))].set_index("run")
    rows = []
    for lam in lams:
        run = mmr_run(lam)
        diff = (0.0, 0.0, 0.0) if lam == OFF else map(float, d.loc[run, ["value", "ci_lo", "ci_hi"]])
        rows.append({"lam": lam, "ndcg": cc.ndcg(results[run], "all", k),
                     "cold_ndcg": cc.ndcg(results[run], "cold", k),
                     "diversity": beyond[run]["diversity"],
                     **dict(zip(("div_diff", "div_ci_lo", "div_ci_hi"), diff))})
    return rows


def variety_table(results: dict, diffs: pd.DataFrame, counts: dict, beyond: dict, k: int) -> pd.DataFrame:
    """Every number of this step, one per row. Recall@100 is left out: MMR cannot change it."""
    # long_table takes (total, late) per group. Only the total is given here, so it makes no "late" rows.
    t = cl.long_table(results, diffs, counts, beyond, k, k)
    return t[t["kind"].isin(["count", f"top{k}"])
             | t["metric"].isin([f"Recall@{k}", f"NDCG@{k}", "diversity"])].reset_index(drop=True)


def print_comparison(t: pd.DataFrame, k: int) -> None:
    metrics, runs = [f"Recall@{k}", f"NDCG@{k}"], list(t["run"].unique())

    def wide(part, text):
        """One row per run and item group, one column per metric."""
        first = part[part["metric"] == metrics[0]]
        show = first[["run", "item_group", "n_users"]].reset_index(drop=True)
        for m in metrics:
            show[m] = [text(r) for r in part[part["metric"] == m].itertuples()]
        return show.assign(unstable=first["unstable"].to_numpy()).to_string(index=False)

    print("\n=== Results (choose group), mean [95% CI] ===")
    print(wide(t[t["kind"] == "result"], lambda r: f"{r.value:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]"))
    diffs = t[t["kind"] == "difference"]
    for other, d in diffs.groupby("against", sort=False):
        print(f"\n=== Paired difference, each run minus {other} [95% CI] ===")
        print(wide(d, cl.ci_text))
    counts = t[t["kind"] == "count"].pivot(index="run", columns="item_group", values="value")
    print(f"\n=== Correct products in the top {k} ===")
    print(counts.loc[runs, ["all", "cold", "longtail", "warm"]].astype(int).to_string())
    print(f"\n=== The top {k} beyond accuracy ===")
    beyond = t[t["kind"] == f"top{k}"].pivot(index="run", columns="metric", values="value").loc[runs]
    print(beyond[["diversity", "distinct_leaf", "cold_share", "coverage"]].to_string(
        float_format=lambda x: f"{x:.5f}"))
    print("distinct_leaf = different categories. Coverage is for half of the validation users, so compare "
          "it only inside this table.")
    print("\n=== Paired difference in diversity [95% CI] ===")
    for r in diffs[diffs["metric"] == "diversity"].itertuples():
        print(f"  {r.run} minus {r.against}: {cl.ci_text(r)}")


# ---------------------------------------------------------------------- E. decision
def pick_lambda(rows: list[dict], keep: float, k: int) -> tuple[float, list[dict], list[str]]:
    """The decision rule, by version 1's choose_lambda. Returns (lambda, rows, reasons in plain words).

    rows: from lambda_rows; the one with lambda 1.0 must be there. A lambda below 1.0 qualifies if its
    overall NDCG@k is at least `keep` of the one without MMR and its diversity is clearly higher (95% CI
    above 0). The qualifying lambda with the highest diversity wins; if there is none, 1.0.
    A missing number never qualifies. The new rows also hold `share_kept` and `qualifies`.
    """
    off = next(r["ndcg"] for r in rows if r["lam"] == OFF)
    needed = ("ndcg", "diversity", "div_diff", "div_ci_lo", "div_ci_hi")
    # choose_lambda looks only at two numbers. Without a lower limit it never lets a lambda pass.
    complete = [bool(np.isfinite([off, *(r[x] for x in needed)]).all()) for r in rows]
    lam, judged = rk.choose_lambda([r if ok else {**r, "div_ci_lo": float("nan")}
                                    for r, ok in zip(rows, complete)], off, keep)
    out, why = [], []
    for r, j, ok in zip(rows, judged, complete):
        share = r["ndcg"] / off if off > 0 else float("nan")
        out.append({**r, "share_kept": share, "qualifies": j["qualifies"]})
        if r["lam"] == OFF:
            continue
        start = f"lambda {r['lam']}: {'QUALIFIES' if j['qualifies'] else 'does not qualify'}."
        if not ok:
            why.append(f"{start} A number is missing.")
            continue
        why.append(f"{start} It keeps {share:.1%} of NDCG@{k} "
                   f"({'enough' if r['ndcg'] >= keep * off else 'too little'}, needs {keep:.0%}). "
                   f"Diversity {r['diversity']:.4f}, difference {r['div_diff']:+.4f} "
                   f"[{r['div_ci_lo']:+.4f}, {r['div_ci_hi']:+.4f}], is "
                   f"{'clearly higher' if r['div_ci_lo'] > 0 else 'not clearly higher'}.")
    n_ok = sum(r["qualifies"] for r in out)
    why.append("No lambda below 1.0 qualifies, so the top list stays without MMR." if n_ok == 0 else
               f"Only {lam} qualifies, so it wins." if n_ok == 1 else
               f"{n_ok} lambdas qualify. {lam} has the highest diversity, so it wins.")
    return lam, out, why


def print_lambda_table(rows: list[dict], cold_users: int, k: int) -> None:
    print(f"\n=== One row per lambda (1.0 = no MMR; cold: {cold_users:,} people"
          f"{', UNSTABLE' if cold_users < UNSTABLE_BELOW else ''}) ===")
    print(pd.DataFrame({
        "lambda": [r["lam"] for r in rows], f"NDCG@{k}": [f"{r['ndcg']:.6f}" for r in rows],
        "share kept": [f"{r['share_kept']:.1%}" for r in rows],
        f"cold NDCG@{k}": [f"{r['cold_ndcg']:.6f}" for r in rows],
        "diversity": [f"{r['diversity']:.4f}" for r in rows],
        "qualifies": ["(no MMR)" if r["lam"] == OFF else "yes" if r["qualifies"] else "no"
                      for r in rows]}).to_string(index=False))


def cold_warning(diffs: pd.DataFrame, lam: float, k: int) -> str | None:
    """Text if the picked lambda clearly lowers cold NDCG@k (95% CI fully below 0), else None."""
    d = diffs[(diffs["run"] == mmr_run(lam)) & (diffs["against"] == mmr_run(OFF))
              & (diffs["item_group"] == "cold") & (diffs["metric"] == f"NDCG@{k}")]
    if d.empty or not d["ci_hi"].iloc[0] < 0:            # empty: the pick is 1.0 itself
        return None
    r = next(d.itertuples())
    few = f" UNSTABLE: only {r.n_users:,} people." if r.n_users < UNSTABLE_BELOW else ""
    return (f"WARNING: lambda {lam} makes the top {k} clearly worse for brand-new products: cold "
            f"NDCG@{k} difference {cl.ci_text(r)}.{few} This does not change the pick.")


def print_summary(rows: list[dict], lam: float, counts: dict, beyond: dict, n_users: int,
                  warning: str | None, keep: float, k: int) -> None:
    picked, off, final = mmr_run(lam), mmr_run(OFF), VERSION_1_FINAL
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We looked at the final top {k} of {n_users:,} people.")
    if lam == OFF:
        print(f"- Pick: lambda 1.0, so no MMR. No lower lambda gave clearly more variety and also kept "
              f"{keep:.0%} of NDCG@{k}.")
    else:
        share = next(r["share_kept"] for r in rows if r["lam"] == lam)
        print(f"- Pick: lambda {lam}. The top {k} is clearly more varied (diversity "
              f"{beyond[off]['diversity']:.3f} -> {beyond[picked]['diversity']:.3f}), and it keeps "
              f"{share:.1%} of NDCG@{k}.")
    for name, words in {off: "version 2 without MMR", picked: "version 2 with the pick",
                        final: "the complete version 1"}.items():
        print(f"- {name} ({words}): {counts[name]['all'][0]:,} correct products in the top {k}, "
              f"{counts[name]['cold'][0]:,} of them brand-new. Diversity {beyond[name]['diversity']:.3f}.")
    if warning:
        print("- Careful: the pick is clearly worse for brand-new products. See the warning above.")
    print("- The comparison with version 1 is information only. It did not change the pick.")
    print("- Be careful: earlier steps used the same people, so these numbers may look a little too good. "
          "The check group has to confirm the complete version 2 in step 5c.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS) -> dict:
    """published: folder with the version 1 tables. published, expect_users: None skips that version 1
    check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, seed, n = cfg["v2"], cfg["seed"], cfg["ranker"]["n_candidates"]
    k, k_ret = cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"]
    lams, keep = sorted(map(float, v2["step5a"]["lambdas"])), v2["step5a"]["keep_ndcg"]
    final_lam, best = float(cfg["rerank"]["mmr_lambda"]), av.avg_run(tv.mix_run(n))
    art = Path(artifacts)
    v2_dir = art / v2["artifacts_subdir"]
    old_dir, out_dir = v2_dir / "step3b", v2_dir / "step5a"
    out_reports = Path(reports or v2["reports_dir"])
    tv.check_vector_files(v2_dir / "step3a")             # stop now, not after the slow loading
    with cc.called_step("5a", "step 3b"):
        rankers, step_3b = load_step_3b(old_dir, cfg)
    set_seed(seed)

    loaded = cl.load_and_check(interim, artifacts, cfg, published, expect_users)
    data, prep, v1_recs = (loaded[x] for x in ("data", "prep", "v1_recs"))
    del loaded                                           # from here on: the choose group only
    users, common, content = prep["user_ids"], data["common"], data["content"][CUT]
    item_index = common["item_index"]
    vectors, _ = tv.load_vectors(v2_dir / "step3a", data["items"], item_index, v2["step3a"])
    with cc.called_step("5a", "step 3b"):
        parts = read_mixed_lists(old_dir / f"candidates_mix_{CUT}.parquet", users, n,
                                 v2["step1b"]["users_per_chunk"], item_index)
        saved = pm.read_top100(old_dir / f"top100_{best}.npz", users)
    v1_scores = version_1_scores(art, users, item_index, v1_recs)
    print(f"All step 3b files are fine: {len(users):,} people, lists of {n}.")

    print(f"\n=== B. Make the scores of {best} again (XGBoost {xgboost.__version__}, CPU) ===")
    base, scores = score_mixed_lists(data, cfg, vectors, rankers, parts)
    differ = check_repeats_step_3b(base, saved, prep, cfg, best)

    print("\n=== C. Apply MMR ===")
    print(f"lambdas {lams}, top {k}. These checks come from version 1: B = the ranker order, C = after "
          f"MMR, lam = lambda.")
    recs = {VERSION_1: v1_recs,
            VERSION_1_FINAL: with_mmr(v1_recs, v1_scores, content, final_lam, k, seed)}
    recs |= {mmr_run(lam): with_mmr(base, scores, content, lam, k, seed) for lam in lams}
    rk.check_lambda_one(recs[mmr_run(OFF)], base)
    results = {name: cl.quiet_evaluate(r, prep, cfg) for name, r in recs.items()}
    for name in recs:
        other = VERSION_1 if name == VERSION_1_FINAL else mmr_run(OFF)
        if name not in (VERSION_1, mmr_run(OFF)):
            rr.check_same_items(recs[name], recs[other], results[name], results[other], k_ret,
                                names=(name, other))

    print("\n=== D. Compare ===")
    n_catalog = len(split.eligible_catalog(data["items"], common["cutoffs"], WINDOW))
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=common["features_dir"]) for name, r in recs.items()}
    counts = {}
    for name, r in recs.items():
        found = cm.found_items(r[:, :k], prep["targets"])
        counts[name] = {g: (sum(map(len, cm.in_group(found, prep["slice_of_item"], g))),)
                        for g in results[name].n_users}
    pairs = pairs_to_compare(lams)
    div = {name: rk.per_user_diversity(r, content, k) for name, r in recs.items()}
    diffs = pd.concat([cl.difference_table(results, pairs), diversity_differences(div, pairs, cfg)],
                      ignore_index=True)
    table = variety_table(results, diffs, counts, beyond, k)
    print_comparison(table, k)

    print("\n=== E. Decision rule ===")
    lam, rows, why = pick_lambda(lambda_rows(lams, results, beyond, diffs, k), keep, k)
    warning = cold_warning(diffs, lam, k)
    print("\n".join(why))
    print_lambda_table(rows, results[mmr_run(OFF)].n_users["cold"], k)
    print(f"\nPick: lambda {lam}.")
    if warning:
        print(f"\n{'!' * 80}\n{warning}\n{'!' * 80}")

    choice = {"lambda": lam, "pick": mmr_run(lam), "why": why, "cold_warning": warning, "lambdas": rows,
              "ranker": best, "version_1_final_lambda": final_lam, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "trees": step_3b["trees"][best], "people_with_another_list_in_safety_check": differ,
              "seed": seed, "xgboost_version": xgboost.__version__, "git_commit": current_commit()}
    out_dir.mkdir(parents=True, exist_ok=True)           # nothing is saved before this line
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "variety.csv", out_dir / "variety_choice.json"]
    table.to_csv(out[0], index=False)
    out[1].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(rows, lam, counts, beyond, len(users), warning, keep, k)
    return {"table": table, "choice": choice, "recs": recs, "scores": scores, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Choose the MMR setting of version 2 (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
