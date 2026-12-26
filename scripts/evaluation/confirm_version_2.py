"""Version 2, step 5c: is the complete version 2 also better for people we never used?

Usage:  python scripts/evaluation/confirm_version_2.py --prepare | --score [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml. --prepare also needs the files of steps 3a, 3b and 5a, and a
GPU helps. Nothing is trained.

Plain words
-----------
* choose / check = two fixed halves of the validation users. Every choice for version 2 was made on the
  choose half. The best of many ideas can look good partly by luck, so the check half has to confirm it.
* version_1_final = the version 1 ranker order with MMR. v2_final = 75 Two-Tower + 25 text products,
  18 clues, the average of the saved rankers, with MMR. popularity = a simple reference.
* rehearsal = the same code makes the lists of the choose group again. They must repeat step 5a.
* freeze = save the lists and their hashes (fingerprints), so that nobody can change them unnoticed.

--prepare: (A) load and check, (B, C) rehearsal, (D) make, check and freeze the lists of the check group.
           It prints and saves no score of the check group.
--score:   compares the frozen lists with the correct products, once. There is no option to do it again.
The rule (decide) and the settings (v2.step5c) were fixed before any result was seen. Nothing about
version 2 changes afterwards, whatever the result is.

Outputs: in {artifacts}/v2/step5c/ the lists, people.json, relevance_people.json, manifest.json (by
--prepare), scoring_started.json, confirmation.csv and confirmation.json (by --score), and
{reports}/confirmation.csv.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import split
from novarec.data import text_embeddings as te
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.models.popularity import Popularity
from novarec.ranking.text_clues import TextClues
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation import final_test as ft
from scripts.ranking import choose_variety as cv
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from scripts.ranking import compare_text_vectors as tv
from scripts.ranking import run_ranker as rr
from scripts.ranking import run_rerank as rk
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw
from scripts.serving.export_serving import item_ids_of

WINDOW, CUT = cl.WINDOW, cl.CUT                          # validation, T1
OLD, NEW, POPULAR = cv.VERSION_1_FINAL, "v2_final", "popularity"
SYSTEMS = (OLD, NEW, POPULAR)
PAIR = [(NEW, OLD)]
DEFAULT_YAML = ROOT / "configs" / "default.yaml"
EXPECTED_CHECK_USERS = 21_792
LIKED, ANY_REVIEW = "liked", "any_review"                # what counts as a correct product
CONFIRMED, NOT_CONFIRMED = "CONFIRMED", "NOT CONFIRMED"
NAMES = {"all": "all products", "cold": "brand-new products", "longtail": "long-tail products",
         "warm": "warm products", "no_positive_history": "products without a like so far"}
stop = ft.stop


def check_settings(cfg: dict) -> None:
    cv.check_settings(cfg)                               # the settings of the steps before
    s = cfg["v2"]["step5c"]
    if not 0 < s["mmr_lambda"] <= 1:
        raise ValueError(f"v2.step5c.mmr_lambda must be above 0 and at most 1, got {s['mmr_lambda']}")
    if not s["score_tol"] > 0 or s["relevance_people"] < 1:
        raise ValueError("v2.step5c.score_tol must be above 0 and relevance_people at least 1")


def must_match_files(interim, art: Path, out_dir: Path, configs: dict) -> dict:
    """{name in the manifest: path} of every file that --score depends on."""
    return {**{f"top100_{name}.npz": out_dir / f"top100_{name}.npz" for name in SYSTEMS},
            "people.json": out_dir / "people.json", **configs,
            "interactions.parquet": Path(interim) / "interactions.parquet",
            "items.parquet": Path(interim) / "items.parquet", "cutoffs.json": art / "cutoffs.json"}


# ---------------------------------------------------------------------- A. files of step 5a
def load_step_5a(folder: Path, report_folders: list[Path], cfg: dict) -> tuple[pd.DataFrame, Path]:
    """(the results of both systems in step 5a, the file they come from). Stops if the lambda differs."""
    path, lam = folder / "variety_choice.json", cfg["v2"]["step5c"]["mmr_lambda"]
    try:
        picked = json.loads(path.read_text())["lambda"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise pm.stop(path, f"missing or unreadable ({e!r})") from e
    if picked != lam:
        raise pm.stop(path, f"step 5a picked lambda {picked}, but v2.step5c.mmr_lambda is {lam}")

    paths, run = [f / "variety.csv" for f in report_folders], cv.mmr_run(float(lam))
    path = next((p for p in paths if p.is_file() and p.stat().st_size > 0), None)
    if path is None:
        raise pm.stop(" or ".join(map(str, paths)), "missing or empty")
    try:
        t = pd.read_csv(path)
        t = t[(t["run"].isin([run, OLD]) & (t["kind"] != "difference"))
              | ((t["run"] == run) & (t["against"] == OLD))]
    except (OSError, ValueError, KeyError) as e:
        raise pm.stop(path, f"unreadable ({e})") from e
    if set(t["run"]) != {run, OLD}:
        raise pm.stop(path, f"it does not hold the results of {run} and {OLD}")
    return t.assign(run=t["run"].replace({run: NEW})).reset_index(drop=True), path


# ---------------------------------------------------------------------- B. the lists of a group
def load_models(data: dict, cfg: dict, art: Path, vectors: np.ndarray, rankers: list) -> tuple[dict, Path]:
    """(everything version 2 needs to make a list, as of T1; the Two-Tower file that was used)."""
    inter, items, common = data["inter"], data["items"], data["common"]
    tower, ckpt = cm.load_two_tower(inter, items, common, cfg, art)
    return {"tower": tower, "rankers": rankers,
            "clues": TextClues(vectors, inter, items, window=CUT, **common),
            "knn": ContentKNN().fit(inter, items, window=CUT, content=data["content"][CUT], **common),
            "cooc": cc.fit_cooccurrence(data, CUT, cfg)}, ckpt


def make_lists(people: dict, data: dict, models: dict, cfg: dict, art: Path) -> dict:
    """The lists of one group of people, best product first, -1 = no product.

    people: only "user_ids" and "seen" (the products they already had). The correct products are not
    given to this function, so they cannot change a list.
    Returns "final" {system: list}, "before_mmr" (version 2), and the Two-Tower's first products as
    "two_tower" and, as version 1 saved them, "old_two_tower"."""
    v2, users, seen = cfg["v2"], people["user_ids"], people["seen"]
    n, k, k_ret = cfg["ranker"]["n_candidates"], cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"]
    index, content = data["common"]["item_index"], data["content"][CUT]
    tower, size = models["tower"], v2["step1b"]["users_per_chunk"]

    ranked = cl.read_version_1(art)
    ranked = ranked[ranked["user_id"].isin(set(users))]
    old, old_tt = cl.version_1_lists(ranked, people, index, cfg, None)
    old_scores = cv.version_1_scores(art, users, index, old)
    del ranked

    # As long as in steps 1b and 3b: another length can cut off equal scores in another way.
    tt = tower.recommend(users, max(*v2["step1b"]["list_sizes"], k_ret), seen)
    mixed = tv.make_mix(people, tt, tower, models["clues"], cfg)
    ids, blocks = item_ids_of(index), [slice(s, s + size) for s in range(0, len(users), size)]
    parts = [(tv.candidate_table(tower, models["knn"], users[b], mixed[b], ids), users[b])
             for b in blocks]
    base, scores = cv.score_mixed_lists(data, cfg, models["clues"].vectors, models["rankers"], parts,
                                        models["clues"], models["cooc"])
    print(f"MMR, first {OLD}, then {NEW}:")
    final = {name: cv.with_mmr(recs, score, content, float(lam), k, cfg["seed"])
             for name, recs, score, lam in ((OLD, old, old_scores, cfg["rerank"]["mmr_lambda"]),
                                            (NEW, base, scores, v2["step5c"]["mmr_lambda"]))}
    return {"final": final, "before_mmr": base, "two_tower": tt[:, :n], "old_two_tower": old_tt[:, :n]}


# ---------------------------------------------------------------------- C. rehearsal
def score_of(result, group: str, metric: str) -> float:
    t = result.table
    return float(t.loc[(t["slice"] == group) & (t["metric"] == metric), "mean"].iloc[0])


def rehearse(made: dict, saved: np.ndarray, step_5a: pd.DataFrame, prep: dict,
             cfg: dict) -> tuple[dict, list]:
    """Do the lists of the choose group repeat steps 3b and 5a? Returns (numbers, [(check, passed)]).

    saved: the order of step 3b before MMR. A missing number never passes."""
    k, tol = cfg["eval"]["k_rank"], cfg["v2"]["step5c"]["score_tol"]
    base, rows = made["before_mmr"], []
    differ = int((base[:, :pm.SAVED] != saved).any(axis=1).sum())
    want, got = (score_of(cl.quiet_evaluate(r, prep, cfg), "all", f"NDCG@{k}") for r in (saved, base))
    order_ok = differ == 0 or abs(got - want) <= tol
    print(f"\nRehearsal: the order before MMR against step 3b. {len(saved) - differ:,} of {len(saved):,} "
          f"people have exactly the same list.\n  overall NDCG@{k}: expected {want:.6f}, actual "
          f"{got:.6f}  {'ok' if order_ok else 'TOO FAR'}")

    old = step_5a[step_5a["kind"] == "result"].set_index(["run", "item_group", "metric"])["value"]
    print(f"\nRehearsal: the final lists against step 5a. Allowed difference: {tol:g}")
    for name, recs in made["final"].items():
        result = cl.quiet_evaluate(recs, prep, cfg)
        for group, words in (("all", "overall"), ("cold", "cold")):
            for metric in (f"NDCG@{k}", f"Recall@{k}"):
                exp, act = float(old.get((name, group, metric), np.nan)), score_of(result, group, metric)
                ok = bool(abs(act - exp) <= tol)
                rows.append({"run": name, "item_group": group, "metric": metric, "expected": exp,
                             "actual": act, "ok": ok})
                print(f"  {name} {words} {metric}: expected {exp:.6f}, actual {act:.6f}  "
                      f"{'ok' if ok else 'TOO FAR'}")
    numbers = {"people_with_another_order": differ, "order_ndcg_expected": want,
               "order_ndcg_actual": got, "final_lists": rows}
    return numbers, [("rehearsal: the order before MMR repeats step 3b", bool(order_ok)),
                     ("rehearsal: both systems repeat the numbers of step 5a",
                      all(r["ok"] for r in rows))]


# ---------------------------------------------------------------------- D. the check group
def check_lists(lists: dict, made: dict, people: dict, choose_users: list, catalog: np.ndarray,
                index: dict, expect_users: int | None) -> list:
    """[(check, passed)] for the lists of the check group. No correct product is needed for this.

    catalog: True for each product that may be recommended."""
    users, seen = people["user_ids"], people["seen"]
    had = [[index[i] for i in seen.get(u, ()) if i in index] for u in users]
    twice = again = outside = 0
    for recs in lists.values():
        s = np.sort(recs, axis=1)
        twice += int(((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).sum())
        again += sum(int(np.isin(row, h).sum()) for row, h in zip(recs, had))
        outside += int((~catalog[recs[recs >= 0]]).sum())
    same = float(ft.same_item_sets(made["two_tower"], made["old_two_tower"]).mean())
    print("\nPeople with a list shorter than the others (there are not enough products for them): "
          + ", ".join(f"{name} {int((r < 0).any(axis=1).sum()):,}" for name, r in lists.items()))
    return [(f"{len(users):,} people"
             + ("" if expect_users is None else f" (expected {expect_users:,})"),
             len(set(users)) == len(users) and expect_users in (None, len(users))
             and all(len(r) == len(users) for r in lists.values())),
            ("none of them is in the choose group", not set(users) & set(choose_users)),
            (f"no product twice in a list ({twice:,} found)", twice == 0),
            (f"no product the person already had ({again:,} found)", again == 0),
            (f"every product is in the catalog ({outside:,} are not)", outside == 0),
            (f"the Two-Tower's first products are those of version 1 for {same:.2%} of the people (at "
             + f"least {tv.SAME_LISTS:.0%} needed)", same >= tv.SAME_LISTS)]


def draw_relevance_people(users: list, n: int, seed: int) -> list:
    """n people for the later relevance check, drawn from all people, in the order of users."""
    if n > len(users):
        stop(f"v2.step5c.relevance_people is {n}, but the group has only {len(users)} people.")
    pick = np.random.default_rng(seed).choice(len(users), n, replace=False)
    return [users[j] for j in sorted(pick)]


def print_checks(checks: list) -> None:
    print("\n=== Checks ===")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")


def stop_if_failed(checks: list) -> None:
    if not all(ok for _, ok in checks):
        print_checks(checks)
        stop("not every check passed (see FAIL above). Nothing was saved, and no score of the check "
             "group was made.")


def list_bytes(users: list, recs: np.ndarray) -> bytes:
    """The content of one .npz file. recs = positions in item_index.json, -1 = no product."""
    f = io.BytesIO()
    np.savez_compressed(f, user_ids=np.array(users, dtype=str), recs=recs.astype(np.int32))
    return f.getvalue()


def read_list(path: Path, users: list) -> np.ndarray:
    with np.load(path) as z:
        ids, recs = z["user_ids"].tolist(), z["recs"].astype(np.int64)
    if ids != users or len(recs) != len(users):
        stop(f"{path} does not hold the people of the check group.")
    return recs


def freeze(files: dict, lists: dict, users: list, out_dir: Path) -> bool:
    """Write files ({name: bytes}), then read them back. True if the disk holds what was meant."""
    out_dir.mkdir(parents=True, exist_ok=True)           # nothing is saved before this line
    # An old manifest must never stand next to new lists, not even after a crash.
    (out_dir / "manifest.json").unlink(missing_ok=True)
    for name, content in files.items():
        (out_dir / name).write_bytes(content)
    return (all(ft.sha256(out_dir / name) == hashlib.sha256(content).hexdigest()
                for name, content in files.items())
            and all(np.array_equal(read_list(out_dir / f"top100_{name}.npz", users), recs)
                    for name, recs in lists.items()))


def prepare(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
            final_path=tw.FINAL_YAML, v2_path=V2_YAML, default_path=DEFAULT_YAML,
            published=ROOT / "reports", expect_users: int | None = cm.EXPECTED_USERS,
            expect_check: int | None = EXPECTED_CHECK_USERS, commit: str | None = None) -> dict:
    """Make and freeze the lists of the check group. published: folder with the version 1 tables.
    published, expect_*: None skips that check, commit: skips git (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, seed, n = cfg["v2"], cfg["seed"], cfg["ranker"]["n_candidates"]
    k_ret, art = cfg["eval"]["k_retrieval"], Path(artifacts)
    v2_dir, out_reports = art / v2["artifacts_subdir"], Path(reports or v2["reports_dir"])
    out_dir, best = v2_dir / "step5c", av.avg_run(tv.mix_run(n))
    for name in ("confirmation.json", "scoring_started.json"):
        if (out_dir / name).exists():
            stop(f"{out_dir / name} exists, so the check group was already scored (or the scoring was "
                 f"started). Its lists are frozen and --prepare will not touch them.")
    commit = ft.resolve_commit(commit)
    needs = ("5c", "steps 3b and 5a")
    with cc.called_step(*needs):
        step_5a, step_5a_path = load_step_5a(v2_dir / "step5a", [v2_dir / "reports", out_reports], cfg)
        rankers, _ = cv.load_step_3b(v2_dir / "step3b", cfg)
    tv.check_vector_files(v2_dir / "step3a")
    set_seed(seed)
    print(f"=== PREPARE: make and freeze the lists of the check group, without a score (commit {commit}) "
          f"===\nMMR lambda: {NEW} {v2['step5c']['mmr_lambda']}, {OLD} {cfg['rerank']['mmr_lambda']}. "
          f"Step 5a results: {step_5a_path}\n")

    loaded = cl.load_and_check(interim, artifacts, cfg, published, expect_users)
    data, everyone, prep, choose = (loaded[x] for x in ("data", "everyone", "prep", "choose"))
    del loaded, everyone["targets"]                      # the check group's correct products are gone
    index = data["common"]["item_index"]
    people = {"user_ids": [u for u, c in zip(everyone["user_ids"], choose) if not c],
              "seen": everyone["seen"]}
    with cc.called_step(*needs):
        saved = pm.read_top100(v2_dir / "step3b" / f"top100_{best}.npz", prep["user_ids"])
    vectors, _ = tv.load_vectors(v2_dir / "step3a", data["items"], index, v2["step3a"])
    models, ckpt = load_models(data, cfg, art, vectors, rankers)

    print("\n=== C. Rehearsal: make the lists of the choose group again ===")
    made = make_lists({x: prep[x] for x in ("user_ids", "seen")}, data, models, cfg, art)
    rehearsal, checks = rehearse(made, saved, step_5a, prep, cfg)
    stop_if_failed(checks)

    print("\n=== D. The lists of the check group (no score) ===")
    users = people["user_ids"]
    made = make_lists(people, data, models, cfg, art)
    popular = Popularity().fit(data["inter"], data["items"], window=CUT, **data["common"])
    lists = {**made["final"], POPULAR: popular.recommend(users, k_ret, people["seen"])}
    lists = {name: r[:, :k_ret] for name, r in lists.items()}
    catalog = np.zeros(len(index), dtype=bool)
    catalog[[index[i] for i in split.eligible_catalog(data["items"], data["common"]["cutoffs"],
                                                      WINDOW)]] = True
    checks += check_lists(lists, made, people, prep["user_ids"], catalog, index, expect_check)
    relevance = draw_relevance_people(users, v2["step5c"]["relevance_people"], seed)
    stop_if_failed(checks)

    configs = {"configs/default.yaml": Path(default_path), "configs/final.yaml": Path(final_path),
               "configs/v2.yaml": Path(v2_path)}
    step_3a, feats = v2_dir / "step3a", art / "features"
    record = [ckpt, art / "ranked_T1.parquet", step_3a / te.VECTORS_FILE, step_3a / te.INFO_FILE,
              *(v2_dir / "step3b" / f"ranker_{tv.mix_run(n)}_seed{s}.json"
                for s in v2["step2b"]["ranker_seeds"]),
              feats / "item_index.json", feats / CUT / "content.npy", feats / CUT / "categories.npz",
              v2_dir / "step5a" / "variety_choice.json"]
    record = {p.relative_to(art).as_posix(): ft.sha256(p) for p in record}
    files = {f"top100_{name}.npz": list_bytes(users, r) for name, r in lists.items()}
    files["people.json"] = json.dumps(users).encode()
    files["relevance_people.json"] = json.dumps(
        {"user_group": "check", "seed": seed, "user_ids": relevance}, indent=2).encode()
    checks.append(("the saved files were read back and are the same", freeze(files, lists, users, out_dir)))
    if not checks[-1][1]:
        print_checks(checks)
        stop(f"the files in {out_dir} do not hold what was just written, so there is no manifest and "
             f"--score cannot start. Check the disk or Google Drive, then run --prepare again.")
    record["relevance_people.json"] = ft.sha256(out_dir / "relevance_people.json")
    manifest = {"git_commit": commit, "window": WINDOW, "user_group": "check", "n_users": len(users),
                "seed": seed, "settings": v2["step5c"],
                "version_1_final_lambda": cfg["rerank"]["mmr_lambda"],
                "must_match": {name: ft.sha256(p) for name, p in
                               must_match_files(interim, art, out_dir, configs).items()},
                "record_only": record, "rehearsal": rehearsal, "checks": [text for text, _ in checks],
                "choose_group": json.loads(step_5a.to_json(orient="records", double_precision=15)),
                "xgboost_version": xgboost.__version__}
    path = out_dir / "manifest.json"                     # the last file: --score needs it
    path.write_text(json.dumps(manifest, indent=2))
    checks.append(("the manifest was read back and is the same", json.loads(path.read_text()) == manifest))
    if not checks[-1][1]:
        path.unlink()
    print("\n" + "\n".join(f"Saved {out_dir / name}" for name in (*files, "manifest.json")))
    print_checks(checks)
    if not checks[-1][1]:
        stop("the manifest was not saved correctly, so it was removed. Run --prepare again.")
    print(f"\nAll {len(checks)} checks passed. The lists of {len(users):,} people are frozen. NO SCORE of "
          f"the check group was made, printed or saved.\nShow this output to your reviewer before you run "
          f"--score.")
    return {"manifest": manifest, "lists": lists, "people": people, "relevance": relevance}


# ---------------------------------------------------------------------- score: load
def read_manifest(path: Path, files: dict) -> dict:
    """The manifest, if every file that the score depends on is still the same."""
    if not path.exists():
        stop(f"{path} not found. Run --prepare first.")
    try:
        man = json.loads(path.read_text())
        old = man["must_match"]
    except (ValueError, KeyError, TypeError) as e:
        stop(f"{path} is unreadable ({e!r}). Nothing was scored.")
    bad = [name for name in sorted({*files, *old})
           if name not in files or not files[name].is_file() or ft.sha256(files[name]) != old.get(name)]
    if bad:
        stop(f"these files are missing or changed after --prepare: {', '.join(bad)}. Nothing was scored.")
    print(f"The {len(files)} files that the score depends on are the same as in --prepare.")
    return man


def load_check_group(interim: str, artifacts: str, cfg: dict) -> tuple[dict, dict]:
    """(data, prep of the check group). Needs no model and no text vectors of step 3a."""
    inter, items, cutoffs, index, feats = rm.load_inputs(interim, artifacts)
    inter = inter[inter["ts"] < cutoffs["T2"]]           # no test event stays in memory
    # The lists hold positions in item_index.json. Those follow from items.parquet, which is checked.
    ids = sorted(items.loc[items["has_meta"].astype(bool), "item_id"])
    if index != {i: j for j, i in enumerate(ids)}:
        stop("item_index.json does not fit items.parquet, so the products in the lists cannot be read. "
             "Nothing was scored.")
    content = rr.load_content(feats, CUT)                # only for the diversity
    rr.check_inputs(items, content, index, CUT)
    prep = rp.prepare_window(inter, items, index, cutoffs, WINDOW, cfg)
    _, check = choose_and_check_groups(prep["user_ids"], cfg["v2"]["choose_frac"], cfg["seed"])
    prep, _ = cm.select_users(prep, np.empty((len(check), 0)), check)
    return {"inter": inter, "items": items, "content": content, "cutoffs": cutoffs, "index": index,
            "features_dir": feats}, prep


def any_review_targets(inter: pd.DataFrame, items: pd.DataFrame, item_index: dict, cutoffs: dict,
                       users: list) -> list[set]:
    """The second look: every product with metadata that a person reviewed in [T1, T2), with any number
    of stars, verified or not. One set of item indices per person in users."""
    _, lo, hi = split.eval_windows(cutoffs)[WINDOW]
    has_meta = items.loc[items["has_meta"].astype(bool), "item_id"]
    late = inter[(inter["ts"] >= lo) & (inter["ts"] < hi) & inter["item_id"].isin(has_meta)]
    by_user = late.assign(idx=late["item_id"].map(item_index)).groupby("user_id")["idx"].agg(set)
    return [by_user.get(u, set()) for u in users]


# ---------------------------------------------------------------------- score: tables
def look_table(results: dict, diffs: pd.DataFrame, counts: dict, beyond: dict, k: int,
               correct_is: str) -> pd.DataFrame:
    """Every number of one look, one per row, in the layout of step 5a plus correct_is."""
    # long_table takes (total, late) per group. Only the total is given here, so it makes no "late" rows.
    t = cl.long_table(results, diffs, counts, beyond, k, k)
    return t.assign(user_group="check", correct_is=correct_is)       # long_table always says "choose"


def print_results(t: pd.DataFrame, metrics: list[str], title: str) -> None:
    """Results and paired differences: one row per run and item group, one column per metric."""
    def show(part, text):
        first = part[part["metric"] == metrics[0]]
        out = first[["run", "item_group", "n_users"]].reset_index(drop=True)
        for m in metrics:
            out[m] = [text(r) for r in part[part["metric"] == m].itertuples()]
        out["unstable"] = np.where(first["unstable"], "UNSTABLE", "")
        print(out.to_string(index=False))
    print(f"\n=== {title}, mean [95% CI] ===")
    show(t[t["kind"] == "result"], lambda r: f"{r.value:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]")
    print(f"\n=== {title}: paired difference, {NEW} minus {OLD} [95% CI] ===")
    show(t[t["kind"] == "difference"], cl.ci_text)
    if t["unstable"].any():
        print(f"UNSTABLE: fewer than {UNSTABLE_BELOW:,} people, so the numbers can move a lot by chance.")


def print_top_k(t: pd.DataFrame, k: int) -> None:
    counts = t[t["kind"] == "count"].pivot(index="run", columns="item_group", values="value")
    groups = [g for g in rp.SLICE_ORDER if g in counts]
    print(f"\n=== Correct products in the top {k} ===")
    print(counts.loc[list(SYSTEMS), groups].astype(int).to_string())
    beyond = t[t["kind"] == f"top{k}"].pivot(index="run", columns="metric", values="value")
    print(f"\n=== The top {k} beyond accuracy ===")
    print(beyond.loc[list(SYSTEMS), list(rk.BEYOND)].to_string(float_format=lambda x: f"{x:.5f}"))
    print("distinct_leaf = different categories. Coverage is for half of the validation users, so compare "
          "it only inside this table.")
    r = next(t[(t["kind"] == "difference") & (t["metric"] == "diversity")].itertuples())
    print(f"Paired difference in diversity, {NEW} minus {OLD} [95% CI]: {cl.ci_text(r)}")


# ---------------------------------------------------------------------- score: decision
def decide(diffs: pd.DataFrame, k: int) -> tuple[str, list[str]]:
    """The decision rule. Returns (CONFIRMED or NOT CONFIRMED, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi, only from the main look.
    Confirmed if, against version_1_final, (1) overall NDCG@k is clearly higher (95% CI above 0) and
    (2) cold NDCG@k is not clearly lower (95% CI not fully below 0). A missing number never confirms.
    """
    d = diffs[(diffs["metric"] == f"NDCG@{k}") & (diffs["run"] == NEW) & (diffs["against"] == OLD)]
    d = d.set_index("item_group")[["value", "ci_lo", "ci_hi"]].astype(float).reindex(["all", "cold"])
    passed, why = [], []
    for (group, r), words in zip(d.iterrows(), ("Overall", "Cold")):
        if r.isna().any():
            ok, text = False, "a number is missing"
        elif group == "all":
            ok = r["ci_lo"] > 0
            text = f"{cl.ci_text(r)} is {'clearly higher' if ok else 'not clearly higher'}"
        else:
            ok = r["ci_hi"] >= 0
            text = f"{cl.ci_text(r)} is {'not clearly lower' if ok else 'clearly lower'}"
        passed.append(bool(ok))
        why.append(f"{words} NDCG@{k}: {'PASS' if ok else 'FAIL'}. The difference {text}.")
    return CONFIRMED if all(passed) else NOT_CONFIRMED, why


def what_got_worse(t: pd.DataFrame, k: int) -> list[str]:
    """Everything that is lower in v2_final than in version_1_final, clear drops first."""
    clear, maybe = [], []
    d = t[(t["kind"] == "difference") & (t["value"] < 0)]
    for r in d.itertuples():
        what = "Diversity" if r.metric == "diversity" else f"{r.metric} for {NAMES[r.item_group]}"
        few = f" (UNSTABLE: only {int(r.n_users):,} people)" if r.unstable else ""
        if r.ci_hi < 0:
            clear.append(f"{what} is clearly lower: {cl.ci_text(r)}{few}.")
        else:
            maybe.append(f"{what} is lower, but this may be chance: {cl.ci_text(r)}{few}.")
    b = t[t["kind"] == f"top{k}"].set_index(["metric", "run"])["value"]
    for metric, words in (("distinct_leaf", "The number of different categories"),
                          ("cold_share", "The share of brand-new products"),
                          ("coverage", "The share of the catalog that is shown to anyone")):
        if b[(metric, NEW)] < b[(metric, OLD)]:
            maybe.append(f"{words} in the top {k} is lower: {b[(metric, OLD)]:.4f} -> "
                         f"{b[(metric, NEW)]:.4f} (no confidence interval).")
    return clear + maybe


def side_by_side(choose: pd.DataFrame, check: pd.DataFrame, k: int) -> pd.DataFrame:
    """The main numbers of both groups of people, one row per number and group."""
    rows = []
    for metric, group in ((f"NDCG@{k}", "all"), (f"NDCG@{k}", "cold"), (f"Recall@{k}", "all"),
                          (f"Recall@{k}", "cold"), ("diversity", "all")):
        for people, t in (("choose", choose), ("check", check)):
            t = t[(t["metric"] == metric) & (t["item_group"] == group)]
            value = t[t["kind"] != "difference"].set_index("run")["value"]
            r = next(t[t["kind"] == "difference"].itertuples())
            rows.append({"number": metric, "products": group, "people": people, OLD: f"{value[OLD]:.4f}",
                         NEW: f"{value[NEW]:.4f}", "difference [95% CI]": cl.ci_text(r)})
    return pd.DataFrame(rows)


def print_summary(decision: str, why: list, choose: pd.DataFrame, check: pd.DataFrame, worse: list,
                  n_users: int, k: int) -> None:
    print("\n=== Summary in plain words ===")
    print(f"- Decision: version 2 is {decision}, for {n_users:,} people who never influenced a choice.")
    for line in why:
        print(f"  {line}")
    print("- The people of the choose group (used for every choice) next to those of the check group (new):")
    print(side_by_side(choose, check, k).to_string(index=False))
    print("- What got worse in the check group:" if worse else
          "- Nothing we measured got worse in the check group.")
    for line in worse:
        print(f"  - {line}")
    print("- These are validation results. Version 2 was not scored on the test window.")
    print("- Brand-new products are in the catalog only if they got a review in our time window, so the "
          "cold results may look too good.")
    print("- The speed of version 2 was not measured.")


def score(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
          final_path=tw.FINAL_YAML, v2_path=V2_YAML, default_path=DEFAULT_YAML,
          commit: str | None = None) -> dict:
    """Score the frozen lists of the check group once. Nothing is trained or changed."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    v2, k, k_ret, art = cfg["v2"], cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"], Path(artifacts)
    out_dir, out_reports = art / v2["artifacts_subdir"] / "step5c", Path(reports or v2["reports_dir"])
    done, started = out_dir / "confirmation.json", out_dir / "scoring_started.json"
    if done.exists():
        stop(f"{done} exists: the check group was already scored. This is done only once.")
    configs = {"configs/default.yaml": Path(default_path), "configs/final.yaml": Path(final_path),
               "configs/v2.yaml": Path(v2_path)}
    files = must_match_files(interim, art, out_dir, configs)
    commit = ft.resolve_commit(commit)
    man = read_manifest(out_dir / "manifest.json", files)
    set_seed(cfg["seed"])
    data, prep = load_check_group(interim, artifacts, cfg)
    users = prep["user_ids"]
    if json.loads(files["people.json"].read_text()) != users:
        stop("the people of the check group are not the ones in people.json. Nothing was scored.")
    recs = {name: read_list(files[f"top100_{name}.npz"], users) for name in SYSTEMS}

    if not started.exists():                             # from here on, --prepare refuses to run
        started.write_text(json.dumps({"date": ft.now(), "prepare_commit": man["git_commit"],
                                       "score_commit": commit}, indent=2))
    print(f"\n=== SCORE the check group: {len(users):,} people, once ===\nLists made at commit "
          f"{man['git_commit']}, scored at commit {commit}.")
    n_catalog = len(split.eligible_catalog(data["items"], data["cutoffs"], WINDOW))
    results = {name: cl.quiet_evaluate(r, prep, cfg) for name, r in recs.items()}
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=data["features_dir"]) for name, r in recs.items()}
    counts = {}
    for name, r in recs.items():
        found = cm.found_items(r[:, :k], prep["targets"])
        counts[name] = {g: (sum(map(len, cm.in_group(found, prep["slice_of_item"], g))),)
                        for g in results[name].n_users}
    div = {name: rk.per_user_diversity(recs[name], data["content"], k) for name in (OLD, NEW)}
    diffs = pd.concat([cl.difference_table(results, PAIR), cv.diversity_differences(div, PAIR, cfg)],
                      ignore_index=True)
    main = look_table(results, diffs, counts, beyond, k, LIKED)
    print_results(main, [f"NDCG@{k}", f"Recall@{k}", f"Recall@{k_ret}"], "Check group")
    print_top_k(main, k)

    print(f"\n=== Decision rule (fixed before any result was seen; {POPULAR} is not part of it) ===")
    decision, why = decide(diffs, k)
    print("\n".join([*why, f"Version 2 is {decision}."]))

    print("\n=== A second look, information only: later reviews with any stars ===")
    print("Here every later review counts as correct, also with few stars or without a verified purchase. "
          "This measures \"had the product\", NOT \"liked it\". It does not change the decision.")
    wide = dict(prep, targets=any_review_targets(data["inter"], data["items"], data["index"],
                                                 data["cutoffs"], users))
    results2 = {name: cl.quiet_evaluate(r, wide, cfg) for name, r in recs.items()}
    nothing = {name: {} for name in recs}
    second = look_table(results2, cl.difference_table(results2, PAIR), nothing, nothing, k, ANY_REVIEW)
    second = second[second["metric"] != f"Recall@{k_ret}"]
    print_results(second, [f"NDCG@{k}", f"Recall@{k}"], "Second look (had the product)")

    table = pd.concat([main, second], ignore_index=True)
    worse = what_got_worse(main, k)
    out_reports.mkdir(parents=True, exist_ok=True)
    # On Colab only artifacts/ is on Google Drive, so the copy there comes first.
    csvs = [out_dir / "confirmation.csv", out_reports / "confirmation.csv"]
    for path in csvs:
        table.to_csv(path, index=False)
    print("\n" + "\n".join(f"Saved {p}" for p in csvs))
    print_summary(decision, why, pd.DataFrame(man["choose_group"]), main, worse, len(users), k)
    result = {"decision": decision, "why": why, "what_got_worse": worse, "window": WINDOW,
              "user_group": "check", "n_users": len(users), "n_users_per_group": results[NEW].n_users,
              "settings": v2, "version_1_final_lambda": man["version_1_final_lambda"],
              "seed": cfg["seed"], "prepare_commit": man["git_commit"], "score_commit": commit,
              "date": ft.now(), "confirmation_csv_sha256": ft.sha256(csvs[0])}
    done.write_text(json.dumps(result, indent=2))        # the last file: it ends the scoring for good
    print(f"\nSaved {done}. The check group is now used. It is never scored again.")
    return {"table": table, "result": result, "recs": recs, "prep": prep, "second_targets": wide["targets"]}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Confirm version 2 once on the check group (validation only).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true", help="make and freeze the lists, without a score")
    g.add_argument("--score", action="store_true", help="score the frozen lists ONCE")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    (prepare if a.prepare else score)(a.interim, a.artifacts, a.reports)
