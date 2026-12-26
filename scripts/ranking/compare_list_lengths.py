"""Version 2, step 1b: does a longer shortlist improve the final top 10?

Usage:  python scripts/ranking/compare_list_lengths.py [--resume] [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml. Trains one Two-Tower (T0, GPU helpful) and one ranker per
list size. Only the list length changes: same 13 features and same ranker settings as version 1.

Plain words
-----------
* shortlist = the Two-Tower products per person that the ranker may choose from (version 1: 100).
* version_1 = the order saved by version 1 (artifacts/ranked_T1.parquet), never rebuilt here.
* new_100 = the same recipe again, with a newly trained T0 model. It should behave like version_1.
  So a longer list must beat both: then the gain comes from the length, not from training again.
* choose / check = two fixed halves of the validation users. Results are only for the choose half.

Steps: (A) load and check version 1, (B) T0 model and its candidates, (C) T1 candidates, (D) train
and score one ranker per list size, (E) compare, (F) pick a size (pick_list_size).
Outputs: {reports}/list_length.csv and, in {artifacts}/v2/, models/ and step1b/ (candidates, rankers,
first 100 products per person, list_length_choice.json).
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import split
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW, compare, evaluate
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.ranking.xgb_ranker import rerank_candidates, train_ranker
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import run_ranker as rr
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw
from scripts.serving.export_serving import item_ids_of

WINDOW, CUT = cm.WINDOW, cm.CUT                          # validation, T1
VERSION_1 = "version_1"
RANKED_COLS = ["user_id", "item_id", "tt_rank", "ranker_rank"]
INFO_KEYS = ("train_users", "holdout_users", "train_rows", "holdout_rows", "best_iteration")


def new_run(n: int) -> str:
    return f"new_{n}"


def quiet_evaluate(recs, prep: dict, cfg: dict):
    with contextlib.redirect_stdout(io.StringIO()):      # same user counts every time
        return evaluate(recs, prep["targets"], prep["slice_of_item"], cfg,
                        user_ids=prep["user_ids"])


# ---------------------------------------------------------------------- A. version 1
def read_version_1(art: Path, more_columns=()) -> pd.DataFrame:
    path = art / "ranked_T1.parquet"
    try:
        return pd.read_parquet(path, columns=[*RANKED_COLS, *more_columns])
    except (OSError, ValueError) as e:                   # missing, empty, damaged, other columns
        raise SystemExit(f"STOP: {path} (the version 1 ranker order) is missing or unreadable: "
                         f"{e}. It is not rebuilt here. Restore the version 1 file.") from e


def version_1_lists(ranked, prep, item_index, cfg, published) -> tuple[np.ndarray, np.ndarray]:
    """(ranker order, Two-Tower order) for all validation users, checked against version 1."""
    width = cfg["eval"]["k_retrieval"]
    recs, tt = (rr.to_recs(ranked, col, prep["user_ids"], item_index, width)
                for col in ("ranker_rank", "tt_rank"))
    if published is not None:
        table = rb.results_table({rr.STAGE_B: {"res": quiet_evaluate(recs, prep, cfg)}})
        rr.check_stage_a(table, Path(published) / "val_ranker.csv", rr.STAGE_B, stage=rr.STAGE_B,
                         label="the published version 1 numbers")
    return recs, tt


def load_and_check(interim: str, artifacts: str, cfg: dict, published, expect_users) -> dict:
    """Section A: load the data, check version 1 on all validation users, keep the choose group.

    data: the inputs without test events. everyone / prep: all validation users / the choose group.
    choose: mask of that group. v1_recs, v1_tt: version 1's ranker and Two-Tower order for it."""
    print("=== A. Load the data and check version 1 ===")
    ranked = read_version_1(Path(artifacts))
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    inter = inter[inter["ts"] < cutoffs["T2"]]           # no test event stays in memory
    content = {w: rr.load_content(feats, w) for w in ("T0", CUT)}
    for w, c in content.items():
        rr.check_inputs(items, c, item_index, w)
    data = {"inter": inter, "items": items, "content": content,
            "common": {"cutoffs": cutoffs, "item_index": item_index, "seed": cfg["seed"],
                       "features_dir": feats}}
    everyone = rp.prepare_window(inter, items, item_index, cutoffs, WINDOW, cfg)
    if expect_users is not None:
        cm.check_values("number of validation users", {"users": expect_users},
                        {"users": len(everyone["user_ids"])}, 0)
    choose, check = choose_and_check_groups(everyone["user_ids"], cfg["v2"]["choose_frac"],
                                            cfg["seed"])
    v1_recs, v1_tt = version_1_lists(ranked, everyone, item_index, cfg, published)
    prep, v1_recs = cm.select_users(everyone, v1_recs, choose)
    print(f"\nValidation users: {choose.sum():,} in the choose group (used below), "
          f"{check.sum():,} in the check group (no new result is made for them).")
    return {"data": data, "everyone": everyone, "prep": prep, "choose": choose,
            "v1_recs": v1_recs, "v1_tt": v1_tt[choose]}


# ---------------------------------------------------------------------- B. T0 model
def make_t0_candidates(data: dict, cfg: dict, folder: Path, out: Path, resume: bool,
                       published) -> float:
    """Train the T0 Two-Tower, check it, save the ranker's training candidates. Returns Recall@100."""
    inter, items, common = data["inter"], data["items"], data["common"]
    n_max, k = max(cfg["v2"]["step1b"]["list_sizes"]), cfg["eval"]["k_retrieval"]
    params = dict(cfg["models"]["two_tower"], epochs=int(cfg["final"]["fixed_epochs"]))
    model = tw.train_window("T0", inter, items, common, params, folder, resume)
    prep = rp.prepare_window(inter, items, common["item_index"], common["cutoffs"],
                             tw.CAND_WINDOWS["T0"], cfg, cut_name="T0")
    recs = model.recommend(prep["user_ids"], max(n_max, k), prep["seen"])
    rows, _ = tw.window_report("T0", model, prep, recs, cfg, cfg["ranker"]["n_candidates"])
    recall = next(float(r["value"]) for r in rows
                  if (r["measure"], r["slice"]) == (f"Recall@{k}", "all"))
    if published is not None:
        old = pd.read_csv(Path(published) / "candidate_report.csv")
        old = old[(old["window"] == "T0") & (old["measure"] == f"Recall@{k}")]
        old = float(old.set_index("slice").loc["all", "value"])
        print(f"\nThe new T0 model file stays in {folder}, even if this check stops the run. "
              f"No result has been saved yet.")
        cm.check_values("T0 Two-Tower, all items", {f"Recall@{k}": old}, {f"Recall@{k}": recall},
                        cfg["v2"]["step1b"]["t0_recall_tol"])

    hit = np.array([bool(f) for f in cm.found_items(recs[:, :n_max], prep["targets"])])
    print(f"\n{hit.sum():,} of {len(hit):,} T0 users have a correct product in their top {n_max}. "
          f"The ranker learns nothing from the others, so only these are kept.")
    small, recs = cm.select_users(prep, recs, hit)
    knn = ContentKNN().fit(inter, items, window="T0", **common)
    tw.export_candidates(model, knn, small["user_ids"], small["seen"], n_max, out,
                         item_ids_of(common["item_index"]), recs)
    return recall


# ---------------------------------------------------------------------- C. T1 candidates
def save_t1_parts(model, knn, prep: dict, tt: np.ndarray, n: int, size: int, folder: Path,
                  item_ids) -> list[tuple[Path, list]]:
    """One candidate file per block of `size` users. Returns [(file, its users)] in user order."""
    for old in folder.glob("part_*.parquet"):            # another block size must not mix two runs
        old.unlink()
    parts, users = [], prep["user_ids"]
    for s in range(0, len(users), size):
        path, block = folder / f"part_{len(parts):03d}.parquet", users[s:s + size]
        tw.export_candidates(model, knn, block, prep["seen"], n, path, item_ids, tt[s:s + size])
        parts.append((path, block))
    return parts


# ---------------------------------------------------------------------- D. rankers
def as_candidates(source) -> pd.DataFrame:
    """A candidate table: a Parquet file, or a table that is already in memory."""
    return source if isinstance(source, pd.DataFrame) else pd.read_parquet(source)


def t0_table(data: dict, t0_path, n: int, cfg: dict) -> pd.DataFrame:
    """The ranker's training table: the first n products of the T0 users.

    t0_path: the candidate file, or the candidates themselves (step 3b)."""
    cands = as_candidates(t0_path)
    table = rr.training_table(data["inter"], data["items"], cands[cands["rank"] <= n],
                              data["common"]["cutoffs"], data["common"]["item_index"],
                              data["content"]["T0"], cfg, expect_t0=None)
    del cands
    rr.check_features(table, f"T0, list of {n}")
    return table


def train_for_size(data: dict, t0_path: Path, n: int, cfg: dict):
    """Ranker trained on the first n Two-Tower products of the T0 users."""
    model, info = train_ranker(t0_table(data, t0_path, n, cfg), cfg)
    print(f"Training users {info['train_users']:,}, hold-out users {info['holdout_users']:,}, rows "
          f"{info['train_rows'] + info['holdout_rows']:,}, best iteration "
          f"{info['best_iteration']} (0-based).")
    return model, {key: info[key] for key in INFO_KEYS}


def score_in_blocks(model, data: dict, parts: list, n: int, width: int) -> np.ndarray:
    """[n_users, width] ranked item indices. Only one part file is in memory at a time.

    This changes nothing in the result: every feature describes one person and one product, so it
    does not depend on who else is in the block."""
    out = []
    for path, users in parts:
        cands = pd.read_parquet(path)
        table = rr.validation_table(data["inter"], data["items"], cands[cands["rank"] <= n],
                                    data["common"]["cutoffs"], data["common"]["item_index"],
                                    data["content"]["T1"])
        del cands
        if not out:
            rr.check_features(table, f"T1, list of {n}, first part")
        ranked = rerank_candidates(model, table)
        del table
        out.append(rr.to_recs(ranked, "ranker_rank", users, data["common"]["item_index"], width))
    return np.vstack(out)


# ---------------------------------------------------------------------- E. compare
def pairs_to_compare(sizes: list[int]) -> list[tuple[str, str]]:
    base, *longer = sizes
    return ([(new_run(n), VERSION_1) for n in sizes] + [(new_run(n), new_run(base)) for n in longer]
            + [(new_run(b), new_run(a)) for a, b in combinations(longer, 2)])


def difference_table(results: dict, pairs) -> pd.DataFrame:
    parts = [compare(results[a], results[b]).assign(run=a, against=b) for a, b in pairs]
    return pd.concat(parts, ignore_index=True).rename(
        columns={"slice": "item_group", "mean_diff": "value"})


def top_k_counts(recs, tt, prep: dict, k: int, first: int) -> dict:
    """item group -> (correct products in the top k, those from after Two-Tower position `first`)."""
    found = cm.found_items(recs[:, :k], prep["targets"])
    late = [f - set(r.tolist()) for f, r in zip(found, tt[:, :first])]
    sl = prep["slice_of_item"]
    return {g: tuple(sum(map(len, cm.in_group(f, sl, g))) for f in (found, late))
            for g in rp.SLICE_ORDER}


def long_table(results: dict, diffs: pd.DataFrame, counts: dict, beyond: dict, k: int,
               first: int) -> pd.DataFrame:
    """Every number of step 1b, one per row."""
    parts = [r.table.rename(columns={"slice": "item_group", "mean": "value"})
             .assign(kind="result", run=name) for name, r in results.items()]
    parts.append(diffs.assign(kind="difference"))
    rows = []
    for name, r in results.items():
        for g, values in counts[name].items():
            for metric, v in zip((f"correct_in_top{k}", f"correct_in_top{k}_from_{first + 1}_on"),
                                 values):
                rows.append({"kind": "count", "run": name, "item_group": g, "metric": metric,
                             "n_users": r.n_users.get(g, 0), "value": v})
        rows += [{"kind": f"top{k}", "run": name, "item_group": "all", "metric": m,
                  "n_users": r.n_users["all"], "value": v} for m, v in beyond[name].items()]
    t = pd.concat([*parts, pd.DataFrame(rows)], ignore_index=True)
    t = t.assign(user_group="choose", unstable=t["n_users"] < UNSTABLE_BELOW)
    return t[["kind", "run", "against", "item_group", "user_group", "metric", "n_users", "value",
              "ci_lo", "ci_hi", "unstable"]]


def print_comparison(results: dict, diffs: pd.DataFrame, counts: dict, beyond: dict, k: int,
                     first: int) -> None:
    print("\n=== Results (choose group), mean [95% CI] ===")
    t = rb.results_table({name: {"res": r} for name, r in results.items()})
    t["unstable"] = t["n_users"] < UNSTABLE_BELOW
    print(rb.pretty(t).to_string(index=False))
    for (a, b), d in diffs.groupby(["run", "against"], sort=False):
        print(f"\n=== Paired difference, {a} minus {b} [95% CI] ===")
        show = d[["item_group", "metric", "n_users"]].copy()
        show["difference"] = [ci_text(r) for r in d.itertuples()]
        print(show.to_string(index=False))
    print(f"\n=== Correct products in the top {k} (in brackets: from Two-Tower position "
          f"{first + 1} or later) ===")
    print(pd.DataFrame({name: {g: f"{a:,} ({b:,})" for g, (a, b) in c.items()}
                        for name, c in counts.items()}).T.to_string())
    print(f"\n=== The top {k} beyond accuracy ===")
    print(pd.DataFrame(beyond).T.to_string(float_format=lambda x: f"{x:.5f}"))
    print("Coverage is for half of the validation users, so compare it only inside this table.")


# ---------------------------------------------------------------------- F. decision
def ci_text(r) -> str:
    return f"{r.value:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"


def retraining_warning(diffs: pd.DataFrame, base: int, k: int) -> str | None:
    """Text if the new run at version 1's size is clearly different from version 1, else None."""
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    r = d.loc[(new_run(base), VERSION_1, "all")]
    if r["ci_lo"] <= 0 <= r["ci_hi"]:
        return None
    return (f"WARNING: {new_run(base)} is NOT the same as version 1: overall NDCG@{k} difference "
            f"{ci_text(r)} does not include 0. The new T0 model or the new code behaves differently, "
            f"so read all results below with care.")


def passes_against(d: pd.DataFrame, run: str, others) -> tuple[bool, list[str]]:
    """Against every run in `others`: overall clearly higher (CI above 0) and cold not clearly lower
    (CI not fully below 0)? d: one metric, indexed by run, against, item_group."""
    ok, notes = True, []
    for other in others:
        overall, cold = (d.loc[(run, other, g)] for g in ("all", "cold"))
        up, safe = bool(overall["ci_lo"] > 0), bool(cold["ci_hi"] >= 0)
        ok = ok and up and safe
        notes.append(f"against {other}, overall {ci_text(overall)} is "
                     f"{'clearly higher' if up else 'not clearly higher'} and cold "
                     f"{ci_text(cold)} is {'not clearly lower' if safe else 'clearly lower'}")
    return ok, notes


def pick_list_size(diffs: pd.DataFrame, sizes: list[int], k: int) -> tuple[int, list[str]]:
    """The decision rule. Returns (list size, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi. sizes: shortest first; the
    shortest is version 1's size and the fallback. A longer list passes if, against BOTH version 1
    and the new shortest list, overall NDCG@k is clearly higher (CI above 0) and cold NDCG@k is not
    clearly lower (CI not fully below 0). A longer passing list replaces a shorter passing one only
    if it is clearly better than it. A missing number (NaN) never passes.
    """
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    base, *longer = sizes
    pick, why = base, []
    for n in longer:
        ok, notes = passes_against(d, new_run(n), (VERSION_1, new_run(base)))
        why.append(f"List of {n}: {'PASS' if ok else 'FAIL'}. NDCG@{k} {'; '.join(notes)}.")
        if ok and pick == base:
            pick = n
        elif ok:
            r = d.loc[(new_run(n), new_run(pick), "all")]
            better = bool(r["ci_lo"] > 0)
            why.append(f"{n} against {pick}: overall {ci_text(r)} is "
                       + ("clearly higher, so the longer list wins." if better else
                          "not clearly higher, so the shorter and faster list wins."))
            pick = n if better else pick
    if pick == base:
        why.append(f"No longer list passed, so the list stays at {base}.")
    return pick, why


def print_summary(results, counts, sizes, pick, warning, k, first) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    n_users = results[VERSION_1].n_users["all"]
    print(f"- We looked at the final top {k} of {n_users:,} people.")
    for name in results:
        total, late = counts[name]["all"]
        label = "Version 1" if name == VERSION_1 else f"New list of {name.split('_')[1]}"
        print(f"- {label}: {total:,} correct products reached the top {k}"
              + (f", {late:,} of them from position {first + 1} or later." if late else "."))
    if warning:
        print("- Careful: the new run at version 1's length does not match version 1. See the "
              "warning above.")
    if pick == sizes[0]:
        print(f"- Pick: stay at {pick}. The longer lists hold more correct products, but the final "
              f"top {k} did not get reliably better.")
    else:
        print(f"- Pick: {pick}. The final top {k} is clearly better than with {sizes[0]}, and "
              f"brand-new products are not clearly worse.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        resume: bool = False, final_path=tw.FINAL_YAML, v2_path=V2_YAML,
        published=ROOT / "reports", tuning_csv="auto",
        expect_users: int | None = cm.EXPECTED_USERS,
        expect_hits: dict | None = cm.EXPECTED_HITS) -> dict:
    """published: folder with the version 1 tables. published, tuning_csv, expect_*: None skips that
    version 1 check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    v2, art = cfg["v2"], Path(artifacts)
    s1b, k = v2["step1b"], cfg["eval"]["k_rank"]
    k_ret, first = cfg["eval"]["k_retrieval"], cfg["ranker"]["n_candidates"]
    sizes = sorted(s1b["list_sizes"])
    if sizes[0] != first:
        raise ValueError(f"the shortest v2.step1b.list_sizes must be version 1's {first}")
    n_max, out_dir = sizes[-1], art / v2["artifacts_subdir"] / "step1b"
    set_seed(cfg["seed"])

    loaded = load_and_check(interim, artifacts, cfg, published, expect_users)
    data, everyone, prep, choose = (loaded[x] for x in ("data", "everyone", "prep", "choose"))
    v1_recs, v1_tt = loaded["v1_recs"], loaded["v1_tt"]
    del loaded                                           # so that `everyone` can be freed below
    inter, items, common = data["inter"], data["items"], data["common"]
    cutoffs, item_index, feats = common["cutoffs"], common["item_index"], common["features_dir"]

    print("\n=== B. T0 Two-Tower and the ranker's training candidates ===")
    t0_path = out_dir / "candidates_T0.parquet"
    t0_recall = make_t0_candidates(data, cfg, art / v2["artifacts_subdir"] / "models", t0_path,
                                   resume, published)
    tw.free_memory()

    print(f"\n=== C. T1 Two-Tower: top {n_max} for the choose group ===")
    model, ckpt = cm.load_two_tower(inter, items, data["common"], cfg, art)
    tt = model.recommend(everyone["user_ids"], max(n_max, k_ret), everyone["seen"])
    csv = tw.find_tuning_csv(art) if tuning_csv == "auto" else tuning_csv
    cm.check_two_tower(tt, everyone, cfg, csv, expect_hits)
    tt = tt[choose]
    del everyone                                         # from here on: the choose group only
    knn = ContentKNN().fit(inter, items, window=CUT, **data["common"])
    parts = save_t1_parts(model, knn, prep, tt, n_max, s1b["users_per_chunk"],
                          out_dir / "candidates_T1", item_ids_of(item_index))
    del model, knn
    tw.free_memory()                                     # the GPU is not needed any more

    recs, training = {VERSION_1: v1_recs}, {}
    for n in sizes:
        print(f"\n=== D. Ranker for a list of {n} ===")
        ranker, training[str(n)] = train_for_size(data, t0_path, n, cfg)
        ranker.save_model(out_dir / f"ranker_{n}.json")
        recs[new_run(n)] = score_in_blocks(ranker, data, parts, n, max(n, k_ret))
        # recs = positions in artifacts/features/item_index.json, -1 = no product
        np.savez_compressed(out_dir / f"top100_{n}.npz",
                            user_ids=np.array(prep["user_ids"], dtype=str),
                            recs=recs[new_run(n)][:, :100].astype(np.int32))

    print("\n=== E. Compare ===")
    n_catalog = len(split.eligible_catalog(items, cutoffs, WINDOW))
    results = {name: quiet_evaluate(r, prep, cfg) for name, r in recs.items()}
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k, features_dir=feats)
              for name, r in recs.items()}
    counts = {name: top_k_counts(r, v1_tt if name == VERSION_1 else tt, prep, k, first)
              for name, r in recs.items()}
    diffs = difference_table(results, pairs_to_compare(sizes))
    warning = retraining_warning(diffs, sizes[0], k)
    if warning:
        print(f"\n{'!' * 80}\n{warning}\n{'!' * 80}")
    print_comparison(results, diffs, counts, beyond, k, first)

    print("\n=== F. Decision rule ===")
    pick, why = pick_list_size(diffs, sizes, k)
    print("\n".join([*why, f"Pick: a list of {pick}."]))

    table = long_table(results, diffs, counts, beyond, k, first)
    choice = {"list_size": pick, "why": why, "warning": warning, "window": WINDOW,
              "user_group": "choose", "n_users": len(prep["user_ids"]), "training": training,
              "t0_recall": t0_recall, "settings": v2, "ranker_params": cfg["ranker"]["params"],
              "seed": cfg["seed"], "t1_checkpoint": ckpt.relative_to(art).as_posix(),
              "git_commit": current_commit()}
    out_csv = Path(reports or v2["reports_dir"]) / "list_length.csv"
    out_json = out_dir / "list_length_choice.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(choice, indent=2))
    print(f"\nSaved {out_csv}\nSaved {out_json}")
    print_summary(results, counts, sizes, pick, warning, k, first)
    return {"table": table, "choice": choice, "recs": recs, "tt": tt, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Final top 10 for longer shortlists (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted T0 training from its _last.pt")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports, resume=a.resume)
