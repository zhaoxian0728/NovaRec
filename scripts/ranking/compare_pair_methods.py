"""Version 2, step 1c: does the ranker learn from the wrong pairs?

Usage:  python scripts/ranking/compare_pair_methods.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files step 1b saved. No GPU and no Two-Tower training.

Plain words
-----------
* pair = one correct and one wrong product from the same person's list. The ranker learns from pairs.
* topk = XGBoost's default: at least one product of each pair is near the top of the current order.
* mean = each product is compared with randomly chosen products from the whole list.
* hold-out = 10% of the ranker's own training people (T0 window), kept aside during training.
* Runs: two_tower (the plain Two-Tower order), version_1, topk_{n} (the step 1b rankers, called new_{n}
  there) and mean_{n} (this step). n = length of the list the ranker may choose from.

Only the pair settings change (v2.step1c.ranker_params). One thing comes along with them: XGBoost 3
also scales its learning steps differently for the two methods.

Steps: (A) load and check version 1 and the step 1b files, (B) train both kinds of ranker and compare
them on their hold-out people, (C) score T1 with the mean rankers, (D) compare, (E) pick (pick_run).
Outputs: {reports}/pair_methods.csv, {reports}/pair_methods_holdout.csv and, in {artifacts}/v2/step1c/,
the mean rankers, their first 100 products per person and pair_method_choice.json.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import split
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW, compare
from novarec.ranking.xgb_ranker import feature_importance, train_ranker
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_list_lengths as cl
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import train_windows as tw

WINDOW, CUT, VERSION_1 = cl.WINDOW, cl.CUT, cl.VERSION_1
TWO_TOWER = "two_tower"
SAVED = 100                                              # products per person in the .npz files
SCORE_TOL = 1e-4                                         # saved lists against list_length.csv
PART_COLS = ["user_id", "item_id", "rank", "tt_score", "content_cos"]


def topk_run(n: int) -> str:
    return f"topk_{n}"


def mean_run(n: int) -> str:
    return f"mean_{n}"


# ---------------------------------------------------------------------- A. step 1b files
def stop(path, problem) -> SystemExit:
    return SystemExit(f"STOP: {path}: {problem}. Nothing was trained or saved. Step 1c needs the "
                      f"files of step 1b exactly as they were saved.")


def read_candidates(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=PART_COLS)
    except (OSError, ValueError) as e:                   # missing, empty, damaged, other columns
        raise stop(path, f"missing or unreadable ({e})") from e


def full_lists(cands: pd.DataFrame, n_max: int) -> bool:
    """True if the rows are complete lists: ranks 1 to n_max, again and again."""
    return len(cands) % n_max == 0 and np.array_equal(
        cands["rank"], np.tile(np.arange(1, n_max + 1), len(cands) // n_max))


def check_parts(folder: Path, users: list, size: int, n_max: int, item_index: dict,
                width: int) -> tuple[list[tuple[Path, list]], np.ndarray]:
    """Check the T1 part files. Returns ([(file, its users)], first `width` Two-Tower products)."""
    parts = [(folder / f"part_{j:03d}.parquet", users[s:s + size])
             for j, s in enumerate(range(0, len(users), size))]
    extra = sorted({p.name for p in folder.glob("part_*.parquet")} - {p.name for p, _ in parts})
    if extra:
        raise stop(folder, f"unexpected part files {extra}")
    tt = np.full((len(users), width), -1, dtype=np.int64)
    row = 0
    for path, block in parts:
        c = read_candidates(path)
        if not np.array_equal(c["user_id"].to_numpy(dtype=object),
                              np.repeat(np.array(block, dtype=object), n_max)):
            raise stop(path, "it does not hold the expected people of the choose group, in order, "
                             f"with {n_max} products each")
        if not full_lists(c, n_max):
            raise stop(path, f"the ranks do not run from 1 to {n_max} for every person")
        idx = c["item_id"].map(item_index)
        if idx.isna().any():
            raise stop(path, "it holds products that are not in item_index.json")
        idx = idx.to_numpy(dtype=np.int64).reshape(len(block), n_max)[:, :width]
        tt[row:row + len(block), :idx.shape[1]] = idx
        row += len(block)
    return parts, tt


def read_top100(path: Path, users: list) -> np.ndarray:
    try:
        with np.load(path) as z:
            ids, recs = z["user_ids"].tolist(), z["recs"].astype(np.int64)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
        raise stop(path, f"missing or unreadable ({e})") from e
    if ids != users or recs.shape != (len(users), SAVED):
        raise stop(path, "its user ids do not match the choose group")
    return recs


def check_saved_scores(results: dict, sizes: list[int], folders: list[Path], k: int) -> None:
    """The saved topk lists must give the overall numbers that step 1b reported."""
    paths = [f / "list_length.csv" for f in folders]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        raise stop(" or ".join(map(str, paths)), "not found")
    try:
        old = pd.read_csv(path)
        old = old[(old["kind"] == "result") & (old["item_group"] == "all")]
        old = old.set_index(["run", "metric"])["value"]
        print(f"\nSafety check: the saved step 1b lists against {path}. "
              f"Allowed difference: {SCORE_TOL:g}")
        bad = []
        for n in sizes:
            t = results[topk_run(n)].table
            new = t[t["slice"] == "all"].set_index("metric")["mean"]
            for m in (f"NDCG@{k}", f"Recall@{k}"):
                exp, got = float(old.loc[(cl.new_run(n), m)]), float(new[m])
                ok = abs(got - exp) <= SCORE_TOL
                print(f"  {topk_run(n)} {m}: expected {exp:.6f}, actual {got:.6f}  "
                      f"{'ok' if ok else 'TOO FAR'}")
                if not ok:
                    bad.append(f"{topk_run(n)} {m}")
    except (OSError, ValueError, KeyError) as e:
        raise stop(path, f"unreadable, or a step 1b result is missing ({e})") from e
    if bad:
        raise stop(path, f"{', '.join(bad)} do not match the saved lists")
    print("  PASS")


def step1b_iterations(path: Path) -> dict:
    """list size -> best iteration in step 1b. Information only, so a missing file is no problem."""
    try:
        training = json.loads(path.read_text())["training"]
        return {int(n): t["best_iteration"] for n, t in training.items()}
    except (OSError, ValueError, KeyError):
        return {}


# ---------------------------------------------------------------------- B. training
def with_mean_pairs(cfg: dict) -> dict:
    """A copy of cfg with v2.step1c.ranker_params added to the ranker settings."""
    params = {**cfg["ranker"]["params"], **cfg["v2"]["step1c"]["ranker_params"]}
    return dict(cfg, ranker=dict(cfg["ranker"], params=params))


def pair_settings(model) -> dict:
    """The pair settings XGBoost really used, read back from the model."""
    config = json.loads(model.get_booster().save_config())
    return config["learner"]["objective"]["lambdarank_param"]


def train_both(table: pd.DataFrame, n: int, cfg: dict, old_iteration):
    """Train a topk and a mean ranker on the same table. Returns (mean ranker, hold-out rows)."""
    k, rows = cfg["eval"]["k_rank"], []
    for method, c in (("topk", cfg), ("mean", with_mean_pairs(cfg))):
        model, info = train_ranker(table, c)
        used = pair_settings(model)["lambdarank_pair_method"]
        if used != method:
            raise SystemExit(f"STOP: XGBoost used '{used}' pairs, but '{method}' was expected. "
                             f"Check the ranker settings and the XGBoost version.")
        before = old_iteration if method == "topk" else None
        print(f"{method} pairs: best iteration {info['best_iteration']} (0-based)"
              + (f", step 1b had {'no saved value' if before is None else before}."
                 if method == "topk" else "."))
        rows.append({"list_size": n, "pair_method": method, "train_users": info["train_users"],
                     "holdout_users": info["holdout_users"],
                     "best_iteration": info["best_iteration"], "step1b_best_iteration": before,
                     "holdout_two_tower": info[f"holdout_ndcg@{k}_two_tower"],
                     "holdout_ranker": info[f"holdout_ndcg@{k}_ranker"]})
    return model, rows                                   # the last one trained: mean


def print_holdout(rows: list[dict], k: int) -> None:
    print(f"\n=== NDCG@{k} on the rankers' own hold-out people (T0 window) ===")
    show = pd.DataFrame(rows)[["list_size", "pair_method", "holdout_users", "holdout_two_tower",
                               "holdout_ranker"]]
    show.columns = ["list size", "pairs", "hold-out people", "Two-Tower order", "ranker"]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("How to read it:\n"
          "- The ranker loses to the Two-Tower order here: the way it trains is the problem.\n"
          "- It wins here but loses on T1: it learned patterns that did not last over time, which is "
          "a different problem.\n"
          "Be careful: these people also decide when training stops, so the ranker looks a little too "
          "good here. A loss says more than a win.\n"
          "Only people with a correct product in their list count, so compare the two columns of one "
          "row, not different list sizes or the T1 results.")
    if any(r["holdout_users"] < UNSTABLE_BELOW for r in rows):
        print(f"UNSTABLE: some groups have fewer than {UNSTABLE_BELOW:,} people, so small gaps may "
              f"be chance.")


def add_t1_differences(rows: list[dict], results: dict, k: int) -> list[dict]:
    """Each hold-out row with the T1 difference (ranker minus Two-Tower order, choose group)."""
    out = []
    for r in rows:
        d = compare(results[f"{r['pair_method']}_{r['list_size']}"], results[TWO_TOWER])
        d = d[(d["slice"] == "all") & (d["metric"] == f"NDCG@{k}")].iloc[0]
        out.append({**r, "t1_diff": d["mean_diff"], "t1_diff_lo": d["ci_lo"],
                    "t1_diff_hi": d["ci_hi"]})
    return out


def explain(r: dict) -> str:
    """One hold-out row (with its T1 difference) in plain words."""
    t1 = ("clearly loses" if r["t1_diff_hi"] < 0 else "clearly wins" if r["t1_diff_lo"] > 0
          else "is not clearly different")
    if not r["holdout_ranker"] > r["holdout_two_tower"]:
        text = (f"does not beat the Two-Tower order even on its own hold-out people. The way it "
                f"trains is the problem. On T1 it {t1}.")
    elif r["t1_diff_hi"] < 0:
        text = ("wins on its hold-out people but clearly loses on T1. It learned patterns that did "
                "not last over time.")
    else:
        text = f"wins on its hold-out people, and on T1 it {t1}."
    return (f"- {r['pair_method']}_{r['list_size']} {text} (Hold-out {r['holdout_ranker']:.4f} "
            f"against {r['holdout_two_tower']:.4f}; T1 difference {r['t1_diff']:+.4f} "
            f"[{r['t1_diff_lo']:+.4f}, {r['t1_diff_hi']:+.4f}].)")


# ---------------------------------------------------------------------- D. compare
def pairs_to_compare(sizes: list[int]) -> list[tuple[str, str]]:
    pairs = [(mean_run(n), other) for n in sizes
             for other in (VERSION_1, topk_run(sizes[0]), topk_run(n))]
    pairs += [(mean_run(b), mean_run(a)) for a, b in combinations(sizes, 2)]
    return list(dict.fromkeys(pairs))                    # mean_100 against topk_100 only once


# ---------------------------------------------------------------------- E. decision
def pick_run(diffs: pd.DataFrame, sizes: list[int], k: int) -> tuple[str, list[str]]:
    """The decision rule. Returns (run, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi. sizes: shortest first.
    A mean run passes if, against BOTH version_1 and the shortest topk run, overall NDCG@k is clearly
    higher and cold NDCG@k is not clearly lower. The shortest passing run is picked first; a longer
    passing run replaces the current pick only if it is clearly better than it. If none passes, the
    shortest topk run (the version 1 recipe) stays. A missing number (NaN) never passes.
    """
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    fallback, pick, why = topk_run(sizes[0]), None, []
    for n in sizes:
        run = mean_run(n)
        ok, notes = cl.passes_against(d, run, (VERSION_1, fallback))
        why.append(f"{run}: {'PASS' if ok else 'FAIL'}. NDCG@{k} {'; '.join(notes)}.")
        if ok and pick is None:
            pick = run
        elif ok:
            r = d.loc[(run, pick, "all")]
            better = bool(r["ci_lo"] > 0)
            why.append(f"{run} against {pick}: overall {cl.ci_text(r)} is "
                       + ("clearly higher, so the longer list wins." if better else
                          "not clearly higher, so the shorter and faster list wins."))
            pick = run if better else pick
    if pick is None:
        why.append(f"No mean run passed, so {fallback} (the version 1 recipe) stays.")
    return pick or fallback, why


def print_summary(results: dict, counts: dict, pick: str, fallback: str, k: int,
                  first: int) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We looked at the final top {k} of {results[VERSION_1].n_users['all']:,} people.")
    for name in results:
        total, late = counts[name]["all"]
        print(f"- {name}: {total:,} correct products reached the top {k}"
              + (f", {late:,} of them from position {first + 1} or later." if late else "."))
    if pick == fallback:
        print(f"- Pick: {pick}, the version 1 recipe. No ranker with mean pairs was reliably better.")
    else:
        print(f"- Pick: {pick}. Its top {k} is clearly better than version 1 and {fallback}, and "
              f"brand-new products are not clearly worse.")
        print("- XGBoost also scales its learning steps differently for mean pairs. So the whole mean "
              "setting is better, not only the choice of pairs.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS) -> dict:
    """published: folder with the version 1 tables. published, expect_users: None skips that version 1
    check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    v2, v2_dir = cfg["v2"], Path(artifacts) / cfg["v2"]["artifacts_subdir"]
    s1b, sizes = v2["step1b"], sorted(v2["step1c"]["list_sizes"])
    k, k_ret, first = cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"], cfg["ranker"]["n_candidates"]
    if sizes[0] != first or not set(sizes) <= set(s1b["list_sizes"]):
        raise ValueError(f"v2.step1c.list_sizes must start at version 1's {first} and use only the "
                         f"sizes of step 1b, {s1b['list_sizes']}")
    n_max, old_dir, out_dir = max(s1b["list_sizes"]), v2_dir / "step1b", v2_dir / "step1c"
    out_reports = Path(reports or v2["reports_dir"])
    set_seed(cfg["seed"])

    loaded = cl.load_and_check(interim, artifacts, cfg, published, expect_users)
    data, prep, v1_recs, v1_tt = (loaded[x] for x in ("data", "prep", "v1_recs", "v1_tt"))
    del loaded                                           # from here on: the choose group only
    users, common = prep["user_ids"], data["common"]
    t0_path = old_dir / "candidates_T0.parquet"
    if not full_lists(read_candidates(t0_path), n_max):
        raise stop(t0_path, f"the ranks do not run from 1 to {n_max} for every person")
    parts, tt = check_parts(old_dir / "candidates_T1", users, s1b["users_per_chunk"], n_max,
                            common["item_index"], k_ret)
    recs = {TWO_TOWER: tt, VERSION_1: v1_recs,
            **{topk_run(n): read_top100(old_dir / f"top100_{n}.npz", users) for n in sizes}}
    results = {name: cl.quiet_evaluate(r, prep, cfg) for name, r in recs.items()}
    check_saved_scores(results, sizes, [v2_dir / "reports", out_reports], k)
    print(f"All step 1b files are fine: {len(parts)} part files, {len(users):,} people.")

    print(f"\n=== B. Train with both pair methods (XGBoost {xgboost.__version__}, CPU) ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    old_iterations = step1b_iterations(old_dir / "list_length_choice.json")
    rankers, holdout = {}, []
    for n in sizes:
        print(f"\n--- List of {n} ---")
        table = cl.t0_table(data, t0_path, n, cfg)
        rankers[n], rows = train_both(table, n, cfg, old_iterations.get(n))
        del table
        rankers[n].save_model(out_dir / f"ranker_mean_{n}.json")
        holdout += rows
    print_holdout(holdout, k)

    print("\n=== C. Score T1 (choose group) with the mean rankers ===")
    for n in sizes:
        r = cl.score_in_blocks(rankers[n], data, parts, n, max(n, k_ret))
        recs[mean_run(n)] = r
        # recs = positions in artifacts/features/item_index.json, -1 = no product
        np.savez_compressed(out_dir / f"top100_mean_{n}.npz", user_ids=np.array(users, dtype=str),
                            recs=r[:, :SAVED].astype(np.int32))
        results[mean_run(n)] = cl.quiet_evaluate(r, prep, cfg)

    print("\n=== D. Compare ===")
    n_catalog = len(split.eligible_catalog(data["items"], common["cutoffs"], WINDOW))
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=common["features_dir"])
              for name, r in recs.items()}
    counts = {name: cl.top_k_counts(r, v1_tt if name == VERSION_1 else tt, prep, k, first)
              for name, r in recs.items()}
    diffs = cl.difference_table(results, pairs_to_compare(sizes))
    cl.print_comparison(results, diffs, counts, beyond, k, first)
    importance = {}
    for n in sizes:
        fi = feature_importance(rankers[n])
        importance[mean_run(n)] = dict(zip(fi["feature"], fi["share"].astype(float)))
        print(f"\n=== Feature importance, {mean_run(n)} (share of total gain) ===")
        print(fi.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    holdout = add_t1_differences(holdout, results, k)
    readings = [explain(r) for r in holdout]
    print("\n=== Where the rankers go wrong ===")
    print("\n".join(readings))

    print("\n=== E. Decision rule ===")
    pick, why = pick_run(diffs, sizes, k)
    print("\n".join([*why, f"Pick: {pick}."]))

    table = cl.long_table(results, diffs, counts, beyond, k, first)
    holdout = pd.DataFrame(holdout)
    choice = {"pick": pick, "why": why, "holdout": readings, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "ranker_params": {"topk": cfg["ranker"]["params"],
                                "mean": with_mean_pairs(cfg)["ranker"]["params"]},
              "feature_importance": importance, "seed": cfg["seed"],
              "xgboost_version": xgboost.__version__, "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "pair_methods.csv", out_reports / "pair_methods_holdout.csv",
           out_dir / "pair_method_choice.json"]
    table.to_csv(out[0], index=False)
    holdout.to_csv(out[1], index=False)
    out[2].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(results, counts, pick, topk_run(sizes[0]), k, first)
    return {"table": table, "holdout": holdout, "choice": choice, "recs": recs, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Two ways to choose training pairs (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
