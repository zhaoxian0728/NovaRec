"""Version 2, step 4b: does learning from weaker likes help the Two-Tower?

Usage:  python scripts/retrieval/check_weaker_likes.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the text vectors of step 3a. Trains 9 Two-Towers (GPU
helpful) and no ranker.

Plain words
-----------
* like = a verified review with 4 or 5 stars. Until now, the models learn only from likes.
* weaker like = an unverified review with 4 or 5 stars, or any review with 3 stars
  (data/weaker_likes.py). It counts less in training: this is its weight.
* Variants: likes_only (the recipe of today), plus_unverified, and plus_both (3 star reviews too).
* seed = the number that starts the random choices in training. Each variant is trained with the same
  seeds, and the scores of each person are averaged over them, because one training can be lucky.
* mixed list = 75 products from the Two-Tower and 25 from the text model, as in step 3b.
* Recall@100 = the share of a person's correct products that is in their list of 100.

Weaker likes change only what the model learns from. Correct products, people, item groups, seen products
and the catalog stay the same. The weights, the seeds (v2.step4b) and the rule (pick_variant) were fixed
before any result was seen. Never change them afterwards.

Steps: (A) load and check, (B) train and make the lists, (C) compare, (D) decide.
Outputs: {reports}/weaker_likes.csv, weaker_likes_seeds.csv and, in {artifacts}/v2/step4b/, the lists of
each model (saved right after its training, used again after a restart) and weaker_likes_choice.json.
The models themselves are not saved.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data.weaker_likes import KINDS, THREE_STAR, UNVERIFIED, weaker_likes
from novarec.eval.bootstrap import bootstrap_ci
from novarec.eval.evaluate import UNSTABLE_BELOW, EvalResult
from novarec.models.content_knn import ContentKNN
from novarec.models.merge import merge_lists
from novarec.models.weighted_two_tower import WeightedTwoTower
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_text_vectors as tv
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import train_windows as tw

WINDOW, CUT, VERSION_1 = cl.WINDOW, cl.CUT, cl.VERSION_1  # validation, T1
LIKES_ONLY, PLUS_UNVERIFIED, PLUS_BOTH = "likes_only", "plus_unverified", "plus_both"
VARIANTS = {LIKES_ONLY: (), PLUS_UNVERIFIED: (UNVERIFIED,), PLUS_BOTH: (UNVERIFIED, THREE_STAR)}
PAIRS = [(PLUS_UNVERIFIED, LIKES_ONLY), (PLUS_BOTH, LIKES_ONLY), (PLUS_BOTH, PLUS_UNVERIFIED)]
MIXED, TOWER = "mixed", "two_tower"                      # the two lists of each model
GO, STOP = "go_to_step_4c", "stop_step_4"
BEST_RECIPE = "avg_mix_100"                              # of step 3b
EXPECTED_COUNTS = {"likes": 910_732, UNVERIFIED: 30_242, THREE_STAR: 45_143}     # step 4a, before T1
VERSION_1_TOL = 0.003                                    # likes_only against version 1's Two-Tower
DAMAGED = (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError, zipfile.BadZipFile,
           zlib.error)
TABLE_COLS = ["kind", "list", "run", "against", "item_group", "user_group", "metric", "n_users",
              "value", "ci_lo", "ci_hi", "unstable"]


# ---------------------------------------------------------------------- A. settings and counts
def check_settings(cfg: dict) -> None:
    s, n, share = cfg["v2"]["step4b"], cfg["ranker"]["n_candidates"], cfg["v2"]["step3b"]["text_share"]
    if set(s["weights"]) != set(KINDS) or not all(0 < w <= 1 for w in s["weights"].values()):
        raise ValueError(f"v2.step4b.weights needs a weight above 0 and at most 1 for each of {KINDS}, "
                         f"got {s['weights']}")
    seeds = s["two_tower_seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or cfg["seed"] in seeds:
        raise ValueError(f"v2.step4b.two_tower_seeds needs at least 2 new seeds without repeats, got "
                         f"{seeds}")
    if not (0 < share < 1 and 1 <= round(n * share) < n):
        raise ValueError(f"v2.step3b.text_share must leave at least 1 of the {n} products for each "
                         f"model, got {share}")


def count_rows(inter: pd.DataFrame, items: pd.DataFrame, weak: pd.DataFrame,
               as_of: float) -> tuple[dict, pd.DataFrame]:
    """(rows per kind, table for printing). Likes: only on products with metadata, as in training."""
    has_meta = items.loc[items["has_meta"].astype(bool), "item_id"]
    likes = inter[(inter["label"] == 1) & (inter["ts"] < as_of) & inter["item_id"].isin(has_meta)]
    liked, rows = set(likes["item_id"]), []
    for kind, t in (("likes", likes), *((k, weak[weak["kind"] == k]) for k in KINDS)):
        products = set(t["item_id"])
        rows.append({"kind": kind, "rows": len(t), "people": t["user_id"].nunique(),
                     "products": len(products), "products without any like": len(products - liked)})
    return {r["kind"]: r["rows"] for r in rows}, pd.DataFrame(rows)


def check_counts(counts: dict, expected: dict) -> None:
    print(f"\nSafety check: rows before {CUT} against step 4a. They must be exactly the same.")
    for kind, exp in expected.items():
        print(f"  {kind}: expected {exp:,}, actual {counts[kind]:,}  "
              f"{'ok' if counts[kind] == exp else 'DIFFERENT'}")
    if counts != expected:
        raise SystemExit("STOP: the number of likes or weaker likes is not the one of step 4a. Nothing "
                         "was trained or saved. Check the data.")
    print("  PASS")


# ---------------------------------------------------------------------- B. saved lists
def list_path(folder: Path, variant: str, seed: int) -> Path:
    return folder / f"lists_{variant}_seed{seed}.npz"


def model_settings(cfg: dict, variant: str, seed: int, cutoff: float, counts: dict, lengths: dict,
                   vectors_hash: str) -> dict:
    """Everything that decides what a model's lists look like. A saved file must match all of it."""
    v2, kinds = cfg["v2"], VARIANTS[variant]
    s = {"variant": variant, "seed": seed, "window": CUT, "cutoff": cutoff,
         "weights": {k: v2["step4b"]["weights"][k] for k in kinds},
         "training_pairs": {k: counts[k] for k in ("likes", *kinds)},
         "two_tower": tv.two_tower_params(cfg), "text_share": v2["step3b"]["text_share"],
         "list_lengths": lengths, "text_vectors_sha256": vectors_hash}
    return json.loads(json.dumps(s))                     # the same form as after reading a file


def read_file(path: Path) -> dict | None:
    """The content of a saved file, or None if it is missing or damaged."""
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            out = {"user_ids": z["user_ids"].tolist(), **json.loads(str(z["info"])),
                   **{x: z[x].astype(np.int64) for x in (TOWER, MIXED)}}
        shape = (len(out["user_ids"]), out["settings"]["list_lengths"]["saved"])
        if len(out["loss"]) < 1 or any(out[x].shape != shape for x in (TOWER, MIXED)):
            raise ValueError("the parts of the file do not fit together")
        return out
    except DAMAGED as e:
        print(f"NOTE: {path} is damaged ({type(e).__name__}). This model is trained again.")
        return None


def read_finished(path: Path, settings: dict, users: list) -> dict | None:
    """A finished model's lists, or None if it must be trained. Other settings or people: stop."""
    out = read_file(path)
    if out is None:
        return None
    old = out["settings"]
    wrong = [f"{key}: saved {old.get(key)!r}, now {settings.get(key)!r}"
             for key in sorted({*old, *settings}) if old.get(key) != settings.get(key)]
    if out["user_ids"] != users:
        wrong.append("the people are not the same")
    if wrong:
        raise SystemExit(f"STOP: {path} was made with other settings: {'; '.join(wrong)}. Nothing was "
                         f"trained or changed. Undo the change, or move the file away by hand.")
    return out


def save_lists(path: Path, users: list, tower: np.ndarray, mixed: np.ndarray, settings: dict,
               loss: list[float]) -> dict:
    """Write under a temporary name, read it back, compare, and only then rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # The lists hold positions in artifacts/features/item_index.json, -1 = no product.
    with open(tmp, "wb") as f:
        np.savez_compressed(f, user_ids=np.array(users, dtype=str), two_tower=tower.astype(np.int32),
                            mixed=mixed.astype(np.int32),
                            info=np.array(json.dumps({"settings": settings, "loss": loss})))
    new = read_file(tmp)
    if new is None or new["user_ids"] != users or new["settings"] != settings or new["loss"] != loss \
            or not (np.array_equal(new[TOWER], tower) and np.array_equal(new[MIXED], mixed)):
        raise SystemExit(f"STOP: {tmp} does not hold what was just written, so it was not renamed. "
                         f"Check the disk or Google Drive, then run the step again.")
    tmp.replace(path)
    return new


# ---------------------------------------------------------------------- B. train
def mixed_list(tower: np.ndarray, text: np.ndarray, n: int, share: float) -> np.ndarray:
    """The mixed lists of n products, filled up with -1 to the width of `tower`."""
    out = np.full(tower.shape, -1, dtype=np.int64)
    out[:, :n] = merge_lists(tower, text, n, share)
    return out


def train_one(data: dict, extra: pd.DataFrame, cfg: dict, seed: int, prep: dict,
              width: int) -> tuple[np.ndarray, list[float]]:
    """Train one Two-Tower as of T1. Returns (its lists for the people in prep, loss per epoch)."""
    model = WeightedTwoTower().fit(data["inter"], data["items"], extra=extra, window=CUT,
                                   params=tv.two_tower_params(cfg), content=data["content"][CUT],
                                   **dict(data["common"], seed=seed))
    recs = model.recommend(prep["user_ids"], width, prep["seen"])
    return recs, [float(h["loss"]) for h in model.history]


# ---------------------------------------------------------------------- C. compare
def average_results(results: list[EvalResult]) -> EvalResult:
    """Average each person's scores over the seeds. The intervals still resample people.

    A person without a correct product in a group stays NaN there."""
    first, per_user, rows = results[0], {}, []
    ev = first.cfg_eval
    for key, scores in first.per_user.items():
        table = np.stack([r.per_user[key] for r in results])
        if not (np.isnan(table) == np.isnan(scores)).all():
            raise ValueError(f"the seeds do not have the same people in {key}")
        per_user[key] = table.mean(axis=0)
        mean, lo, hi = bootstrap_ci(per_user[key], ev["bootstrap_samples"], ev["ci_level"], ev["seed"])
        n = first.n_users[key[0]]
        rows.append({"slice": key[0], "metric": key[1], "n_users": n, "mean": mean, "ci_lo": lo,
                     "ci_hi": hi, "unstable": n < UNSTABLE_BELOW})
    return EvalResult(pd.DataFrame(rows), per_user, first.n_users, first.user_ids, ev)


def mean_of(result: EvalResult, group: str, metric: str) -> float:
    t = result.table
    return float(t.loc[(t["slice"] == group) & (t["metric"] == metric), "mean"].iloc[0])


def seed_table(by_model: dict, seeds: list[int], metric: str) -> pd.DataFrame:
    """One row per seed: overall and cold score of the mixed lists, then average and std."""
    rows = [{"seed": s, **{f"{name}_{v}": mean_of(by_model[(MIXED, v, s)], group, metric)
                           for name, group in (("overall", "all"), ("cold", "cold")) for v in VARIANTS}}
            for s in seeds]
    return av.with_average_and_std(pd.DataFrame(rows))


def average_counts(lists: dict, seeds: list[int], prep: dict, n: int) -> dict:
    """variant -> item group -> correct products in the mixed lists, averaged over the seeds."""
    out = {}
    for v in VARIANTS:
        each = [cl.top_k_counts(lists[(v, s)][MIXED], lists[(v, s)][TOWER], prep, n, n) for s in seeds]
        out[v] = {g: float(np.mean([c[g][0] for c in each])) for g in each[0]}
    return out


def long_table(results: dict, diffs: dict, counts: dict, n: int, k: int) -> pd.DataFrame:
    """Every number, one per row. The order inside a mixed list has no meaning before a ranker sorts
    it, so only Recall@k is kept for those lists."""
    parts = [r.table.rename(columns={"slice": "item_group", "mean": "value"})
             .assign(kind="result", list=name, run=run) for (name, run), r in results.items()]
    parts += [d.assign(kind="difference", list=name) for name, d in diffs.items()]
    n_users = results[(MIXED, LIKES_ONLY)].n_users
    parts.append(pd.DataFrame([{"kind": "count", "list": MIXED, "run": v, "item_group": g,
                                "metric": f"correct_in_top{n}", "n_users": n_users.get(g, 0),
                                "value": x} for v, c in counts.items() for g, x in c.items()]))
    t = pd.concat(parts, ignore_index=True)
    t = t[(t["list"] != MIXED) | (t["kind"] == "count") | (t["metric"] == f"Recall@{k}")]
    t = t.assign(user_group="choose", unstable=t["n_users"] < UNSTABLE_BELOW)
    return t[TABLE_COLS].reset_index(drop=True)


def print_table(table: pd.DataFrame) -> None:
    for name, words in ((MIXED, "mixed lists, the main result"), (TOWER, "Two-Tower alone")):
        t = table[table["list"] == name]
        r = t[t["kind"] == "result"]
        print(f"\n=== {words[0].upper() + words[1:]} (choose group), mean [95% CI] ===")
        print(pd.DataFrame({"run": r["run"], "items": r["item_group"], "metric": r["metric"],
                            "users": r["n_users"].map("{:,}".format),
                            "score": [f"{x.value:.4f} [{x.ci_lo:.4f}, {x.ci_hi:.4f}]"
                                      for x in r.itertuples()]}).to_string(index=False))
        for (a, b), d in t[t["kind"] == "difference"].groupby(["run", "against"], sort=False):
            print(f"\n=== Paired difference, {a} minus {b}, {words} [95% CI] ===")
            print(pd.DataFrame({"items": d["item_group"], "metric": d["metric"],
                                "users": d["n_users"].map("{:,}".format),
                                "difference": [cl.ci_text(x) for x in d.itertuples()]}
                               ).to_string(index=False))
    weak = table.loc[(table["kind"] == "result") & table["unstable"], "item_group"].unique()
    if len(weak):
        print(f"UNSTABLE (fewer than {UNSTABLE_BELOW:,} users): {', '.join(weak)}")


def version_1_warning(ours: float, version_1: float, k: int) -> str | None:
    """Text if likes_only does not behave like version 1's Two-Tower, else None."""
    if abs(ours - version_1) <= VERSION_1_TOL:
        return None
    return (f"WARNING: {LIKES_ONLY} (Two-Tower alone) has Recall@{k} {ours:.4f}, but version 1's own "
            f"Two-Tower has {version_1:.4f} for the same people. The difference is more than "
            f"{VERSION_1_TOL:g}, so read all results with care.")


# ---------------------------------------------------------------------- D. decision
def pick_variant(diffs: pd.DataFrame, k: int) -> tuple[str, list[str]]:
    """The decision rule, on Recall@k of the mixed lists. Returns (variant, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi.
    A new variant passes if, against likes_only, overall is clearly higher (95% CI above 0) and cold is
    not clearly lower (95% CI not fully below 0).
    1. Only one passes: pick it.
    2. Both pass: plus_both only if it is clearly higher overall than plus_unverified, otherwise
       plus_unverified, the simpler one.
    3. None passes: likes_only. Step 4 stops.
    A missing number (NaN or no row) never passes.
    """
    d = diffs[diffs["metric"] == f"Recall@{k}"].set_index(["run", "against", "item_group"])
    d = d[["value", "ci_lo", "ci_hi"]].astype(float).reindex(pd.MultiIndex.from_tuples(
        [(a, b, g) for a, b in PAIRS for g in ("all", "cold")], names=d.index.names))
    d = d.where(d.notna().all(axis=1), np.nan)
    passed, why = [], []
    for run in (PLUS_UNVERIFIED, PLUS_BOTH):
        ok, notes = cl.passes_against(d, run, (LIKES_ONLY,))
        why.append(f"{run}: {'PASS' if ok else 'FAIL'}. Recall@{k} {notes[0]}.")
        if ok:
            passed.append(run)
    if not passed:
        return LIKES_ONLY, [*why, (f"No new variant passed, so step 4 stops here and {BEST_RECIPE} "
                                   f"stays the best recipe.")]
    if len(passed) == 1:
        return passed[0], [*why, f"Only {passed[0]} passed, so it wins."]
    r = d.loc[(PLUS_BOTH, PLUS_UNVERIFIED, "all")]
    better = bool(r["ci_lo"] > 0)
    return (PLUS_BOTH if better else PLUS_UNVERIFIED), [
        *why, f"Both passed. {PLUS_BOTH} against {PLUS_UNVERIFIED}: overall {cl.ci_text(r)} is "
        + (f"clearly higher, so {PLUS_BOTH} wins." if better
           else f"not clearly higher, so the simpler {PLUS_UNVERIFIED} wins.")]


def print_summary(n_users: int, counts: dict, n_seeds: int, pick: str, warning: str | None,
                  n: int) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We compared the mixed lists of {n} products of {n_users:,} people. Each variant was "
          f"trained {n_seeds} times, and the scores were averaged.")
    for v, c in counts.items():
        print(f"- {v}: {c['all']:,.1f} correct products in the lists on average, {c['cold']:,.1f} of "
              f"them brand-new.")
    if warning:
        print("- Careful: likes_only does not match version 1's Two-Tower. See the warning above.")
    if pick == LIKES_ONLY:
        print(f"- Decision: step 4 stops here. No variant with weaker likes passed the rule, so "
              f"{BEST_RECIPE} stays the best recipe.")
    else:
        print(f"- Decision: go on to step 4c with {pick}. It finds clearly more correct products, and "
              f"brand-new products are not clearly worse.")
    print("- A pass only means \"go on to step 4c\". It does NOT mean that the top 10 is better: no "
          "ranker was trained here.")
    print(f"- Be careful: earlier steps used the same people, and two variants had a chance to pass. So a "
          f"good result may partly be luck. The intervals cover luck in the people, not all luck in "
          f"training: {n_seeds} seeds make that smaller, but not zero. The check group has to confirm "
          f"everything at the end of version 2.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS,
        expect_counts: dict | None = EXPECTED_COUNTS) -> dict:
    """published: folder with the version 1 tables. published, expect_*: None skips that check (toy
    tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, n, k = cfg["v2"], cfg["ranker"]["n_candidates"], cfg["eval"]["k_retrieval"]
    seeds, share, metric = v2["step4b"]["two_tower_seeds"], v2["step3b"]["text_share"], f"Recall@{k}"
    v2_dir = Path(artifacts) / v2["artifacts_subdir"]
    out_dir, out_reports = v2_dir / "step4b", Path(reports or v2["reports_dir"])
    tv.check_vector_files(v2_dir / "step3a")             # stop now, not after the slow loading
    set_seed(cfg["seed"])

    loaded = cl.load_and_check(interim, artifacts, cfg, published, expect_users)
    data, prep, v1_tt = (loaded[x] for x in ("data", "prep", "v1_tt"))
    del loaded                                           # from here on: the choose group only
    inter, items, common, users = data["inter"], data["items"], data["common"], prep["user_ids"]
    cutoff = common["cutoffs"][CUT]
    vectors, info = tv.load_vectors(v2_dir / "step3a", items, common["item_index"], v2["step3a"])

    weak = weaker_likes(inter, items, cutoff, v2["step4b"]["weights"])
    counts, show = count_rows(inter, items, weak, cutoff)
    if expect_counts is not None:
        check_counts(counts, expect_counts)
    print(f"\nWhat the models can learn from, before {CUT}:")
    print(show.to_string(index=False, formatters={c: "{:,}".format for c in show.columns[1:]}))

    width = max(n, k)
    # The text model makes long lists first, as in step 3b: another length can break ties differently.
    lengths = {"mixed": n, "saved": width, "text": max(n, *v2["list_sizes"])}
    models = [(v, s) for s in seeds for v in VARIANTS]
    settings = {(v, s): model_settings(cfg, v, s, cutoff, counts, lengths, info["vectors_sha256"])
                for v, s in models}
    lists = {key: read_finished(list_path(out_dir, *key), settings[key], users) for key in models}

    n_text = round(n * share)
    print(f"\n=== B. Train {len(models)} Two-Towers ({len(VARIANTS)} variants, {len(seeds)} seeds) ===")
    print(f"Mixed list = {n - n_text} products from the Two-Tower and {n_text} from the text model.")
    text = None
    if any(x is None for x in lists.values()):
        text = ContentKNN().fit(inter, items, window=CUT, content=vectors, **common).recommend(
            users, lengths["text"], prep["seen"])
    del vectors
    for key in models:
        variant, seed = key
        print(f"\n--- {variant}, seed {seed} ---")
        if lists[key] is None:
            start = time.perf_counter()
            tower, loss = train_one(data, weak[weak["kind"].isin(VARIANTS[variant])], cfg, seed, prep,
                                    width)
            tw.free_memory()
            lists[key] = save_lists(list_path(out_dir, *key), users, tower,
                                    mixed_list(tower, text, n, share), settings[key], loss)
            print(f"Trained and saved in {(time.perf_counter() - start) / 60:.1f} minutes.")
        else:
            print("Already finished with the same settings, so the saved lists are used.")
        print("Loss per epoch: " + ", ".join(f"{x:.4f}" for x in lists[key]["loss"]))

    print("\n=== C. Compare ===")
    by_model = {(x, v, s): cl.quiet_evaluate(lists[(v, s)][x], prep, cfg)
                for x in (MIXED, TOWER) for v, s in models}
    results = {(x, v): average_results([by_model[(x, v, s)] for s in seeds])
               for x in (MIXED, TOWER) for v in VARIANTS}
    results[(TOWER, VERSION_1)] = cl.quiet_evaluate(v1_tt[:, :width], prep, cfg)
    diffs = {x: cl.difference_table({v: results[(x, v)] for v in VARIANTS}, PAIRS)
             for x in (MIXED, TOWER)}
    correct = average_counts(lists, seeds, prep, n)
    table = long_table(results, diffs, correct, n, k)
    print_table(table)
    seed_rows = seed_table(by_model, seeds, metric)
    print(f"\n=== {metric} of the mixed lists, one row per seed ===")
    print(seed_rows.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\n=== Correct products in the mixed lists of {n}, average over {len(seeds)} seeds ===")
    print(pd.DataFrame(correct).T.to_string(float_format=lambda x: f"{x:,.1f}"))
    ours, old = (mean_of(results[(TOWER, x)], "all", metric) for x in (LIKES_ONLY, VERSION_1))
    print(f"\n{metric} of the Two-Tower alone: {LIKES_ONLY} {ours:.4f}, version 1's own {old:.4f}.")
    warning = version_1_warning(ours, old, k)
    if warning:
        print(f"\n{'!' * 80}\n{warning}\n{'!' * 80}")

    print("\n=== D. Decision rule ===")
    pick, why = pick_variant(diffs[MIXED], k)
    decision = STOP if pick == LIKES_ONLY else GO
    print("\n".join([*why, f"Pick: {pick}. Decision: {decision}."]))

    choice = {"pick": pick, "decision": decision, "why": why, "warning": warning, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "two_tower_params": tv.two_tower_params(cfg), "rows": show.to_dict("records"),
              "correct_in_mixed_lists": correct,
              "loss": {f"{v}_seed{s}": lists[(v, s)]["loss"] for v, s in models},
              "text_vectors": info, "seed": cfg["seed"], "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "weaker_likes.csv", out_reports / "weaker_likes_seeds.csv",
           out_dir / "weaker_likes_choice.json"]
    table.to_csv(out[0], index=False)
    seed_rows.to_csv(out[1], index=False)
    out[2].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(len(users), correct, len(seeds), pick, warning, n)
    return {"table": table, "seeds": seed_rows, "choice": choice, "lists": lists, "results": results,
            "prep": prep, "v1_tt": v1_tt}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Two-Towers that also learn from weaker likes "
                                             "(validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
