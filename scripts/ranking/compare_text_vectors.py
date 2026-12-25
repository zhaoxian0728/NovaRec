"""Version 2, step 3b: do the language model text vectors improve the final top 10?

Usage:  python scripts/ranking/compare_text_vectors.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files steps 1b, 2b and 3a saved. Trains only rankers.
A GPU helps: the two saved Two-Towers score products again, but they are never trained here.

Plain words
-----------
* text vector = numbers from a small language model that describe a product's text (step 3a).
* clue = a feature: one number about a person and a product that the ranker may use.
* averaged ranker = 10 rankers with 10 seeds whose scores are averaged, so most training luck cancels.
* Runs: two_tower (the plain Two-Tower order), version_1 and three averaged rankers:
  avg_cooc_100 = the best recipe so far: a Two-Tower list of 100 and 16 clues,
  avg_text_100 = the same list, plus two clues from the text vectors (ranking/text_clues.py),
  avg_mix_100  = the same 18 clues, but 25 of the 100 products come from the new text model.

The share (v2.step3b.text_share), the seeds (v2.step2b.ranker_seeds) and the rule (pick_text_run) were
fixed before any result was seen. Never change them afterwards.

Steps: (A) load and check, (B) make the mixed lists and the clues, (C) train, score, check that
avg_cooc_100 repeats step 2b, save, (D) compare, (E) decide. Nothing is written before the check in C.
Outputs: {reports}/text_vectors.csv, text_vectors_seeds.csv, text_vectors_lists.csv and, in
{artifacts}/v2/step3b/, the new rankers, the first 100 products per person of both new averages, the
mixed candidate lists and text_vectors_choice.json.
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
from novarec.data import text_embeddings as te
from novarec.eval.diversity import beyond_accuracy
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.models.content_knn import ContentKNN
from novarec.models.cooccurrence import COOC_COLS
from novarec.models.merge import merge_lists
from novarec.models.two_tower import TwoTower
from novarec.ranking.text_clues import EMBED_COLS, TextClues
from novarec.ranking.xgb_ranker import feature_importance, train_ranker
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import run_ablation as ra
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw
from scripts.serving.export_serving import item_ids_of

WINDOW, CUT, VERSION_1, TWO_TOWER = cc.WINDOW, cc.CUT, cc.VERSION_1, cc.TWO_TOWER
TEXT_COLS = (*cc.ALL_COLS, *EMBED_COLS)                  # 13 + 3 + 2 clues
SAME_LISTS = 0.99                                        # share of T0 people with the step 1b products
TT_SCORE_TOL = 1e-3                                      # T1 Two-Tower scores against step 1b
SMALL_GROUPS = {"cold": "brand-new", "longtail": "long-tail"}


def text_run(n: int) -> str:
    return f"text_{n}"


def mix_run(n: int) -> str:
    return f"mix_{n}"


def averages_of(n: int) -> tuple[str, str, str]:
    """The names of the three averaged rankers: today's best, new clues, new clues and candidates."""
    return tuple(av.avg_run(r) for r in (cc.cooc_run(n), text_run(n), mix_run(n)))


# ---------------------------------------------------------------------- A. settings and files
def check_settings(cfg: dict) -> None:
    av.check_settings(cfg)                               # the seeds, clue settings and saved lists
    n, share = cfg["ranker"]["n_candidates"], cfg["v2"]["step3b"]["text_share"]
    if not (0 < share < 1 and 1 <= round(n * share) < n):
        raise ValueError(f"v2.step3b.text_share must leave at least 1 of the {n} products for each "
                         f"model, got {share}")


def two_tower_params(cfg: dict) -> dict:
    return dict(cfg["models"]["two_tower"], epochs=int(cfg["final"]["fixed_epochs"]))


def check_t0_file(folder: Path, cfg: dict) -> None:
    """Stop early if the saved T0 Two-Tower is missing, damaged or made with other settings."""
    path, params = folder / "two_tower_T0.pt", two_tower_params(cfg)
    state = ra._read(path)
    try:
        meta = state["meta"]
        got = (meta["params"], meta["window"], meta["seed"], state["epoch"] + 1)
    except (TypeError, KeyError) as e:
        raise SystemExit(f"STOP: {path} (the T0 Two-Tower of step 1b) is missing or damaged. It is "
                         f"never trained here. Restore the file or run step 1b again. Nothing was "
                         f"saved.") from e
    if got != (tw.meta_params(params), "T0", cfg["seed"], params["epochs"]):
        raise SystemExit(f"STOP: {path} was made with other settings than configs/final.yaml. Nothing "
                         f"was saved.")


def check_vector_files(folder: Path) -> None:
    if not te.both_saved(folder):
        raise te.stop(f"there are no saved text vectors in {folder.as_posix()}/. They are never made "
                      f"here. Run step 3a first. Nothing was saved.")


def load_vectors(folder: Path, items: pd.DataFrame, item_index: dict,
                 s3a: dict) -> tuple[np.ndarray, dict]:
    """The vectors of step 3a with all its checks. Never makes new ones."""
    def never(**settings):
        check_vector_files(folder)
        raise te.stop("the text vectors are never made in step 3b.")
    ids, texts = te.product_texts(items, item_index)
    settings = {key: s3a[key] for key in ("text_model", "max_word_pieces", "batch_size")}
    vectors, info, _ = te.saved_or_new(folder, ids, texts, settings, never)
    print(f"\nThe text vectors of step 3a are fine: {len(ids):,} products, {info['dims']} numbers each.")
    return vectors, info


def load_t0_tower(data: dict, cfg: dict, folder: Path) -> TwoTower:
    try:
        return TwoTower().fit(data["inter"], data["items"], window="T0", params=two_tower_params(cfg),
                              ckpt_dir=folder, from_checkpoint=True, **data["common"])
    except ValueError as e:                              # other data than in step 1b
        raise SystemExit(f"STOP: {e} Nothing was saved.") from e


def check_t0_lists(recs: np.ndarray, users: list, t0_path: Path, n: int, item_index: dict) -> None:
    """The loaded T0 Two-Tower must find the same first n products as step 1b, in any order: another
    GPU can swap products with almost equal scores."""
    old = pm.read_candidates(t0_path)
    old = old[old["rank"] <= n]                          # full lists: load_step_1b checked that
    people = old["user_id"].to_numpy(dtype=object)[::n]
    row = pd.Index(users).get_indexer(people)
    if (row < 0).any():
        raise SystemExit(f"STOP: {t0_path} holds people who are not T0 users. Nothing was saved.")
    old = old["item_id"].map(item_index).to_numpy(dtype=np.int64).reshape(len(people), n)
    new = recs[row, :n]
    same = (np.sort(new, axis=1) == np.sort(old, axis=1)).all(axis=1)
    print(f"\nSafety check: the first {n} products of the loaded T0 Two-Tower against step 1b.\n"
          f"  The same products for {same.sum():,} of {len(same):,} people ({same.mean():.2%}), at "
          f"least {SAME_LISTS:.0%} needed. Also in the same order: "
          f"{(new == old).all(axis=1).sum():,}.")
    if not same.mean() >= SAME_LISTS:
        raise SystemExit("STOP: the T0 Two-Tower does not repeat the lists of step 1b. Nothing was "
                         "saved. Check the file and the data.")
    print("  PASS")


def check_t1_scores(tower, parts: list, tt: np.ndarray, n: int) -> None:
    """The loaded T1 Two-Tower must be the one that made the step 1b lists."""
    worst, s = 0.0, 0
    for path, block in parts:
        old = pm.read_candidates(path)
        old = old.loc[old["rank"] <= n, "tt_score"].to_numpy().reshape(len(block), n)
        new = tower.score_items(block, tt[s:s + len(block), :n])
        worst = max(worst, float(np.nan_to_num(np.abs(new - old), nan=np.inf).max()))
        s += len(block)
    ok = worst <= TT_SCORE_TOL
    print(f"\nSafety check: the scores of the loaded T1 Two-Tower against step 1b. Allowed difference: "
          f"{TT_SCORE_TOL:g}\n  {'PASS' if ok else 'TOO FAR'}")
    if not ok:
        raise SystemExit(f"STOP: the T1 Two-Tower gives other scores than in step 1b (largest "
                         f"difference {worst:.6f}). Nothing was saved. Check the checkpoint.")


# ---------------------------------------------------------------------- B. mixed lists
def mixed_lists(tt: np.ndarray, text: np.ndarray, tower, users: list, n: int,
                share: float) -> np.ndarray:
    """[n_users, n] item indices; column j holds the product with rank j + 1.

    merge_lists takes the first n - round(n * share) Two-Tower products, then new text picks. If the
    text model has too few, more Two-Tower products fill the list. rank follows the Two-Tower score.
    The first Two-Tower products already have the highest scores, so they keep their places and only
    the rest is sorted. (Sorting them again could swap equal products because of rounding.) Ties in the
    rest: Two-Tower products first, then the text model's order.
    """
    merged = merge_lists(tt, text, n, share)
    first = n - round(n * share)
    score = tower.score_items(users, merged)
    # merge_lists puts the text picks between the first Two-Tower products and the fill-up products.
    n_first = (tt[:, :first] >= 0).sum(axis=1)
    n_text = np.array([min(n - first, len(set(s[s >= 0].tolist()) - set(p.tolist())))
                       for s, p in zip(text[:, :n], tt[:, :first])], dtype=np.int64)
    row, place = np.indices(merged.shape)
    fixed = place < n_first[:, None]
    is_text = ~fixed & ((place < (n_first + n_text)[:, None]) | (n_first < first)[:, None])
    low_first = np.where(fixed, 0.0, -np.nan_to_num(score.astype(np.float64), nan=-np.inf))
    order = np.lexsort((place.ravel(), is_text.ravel(), low_first.ravel(), ~fixed.ravel(),
                        merged.ravel() < 0, row.ravel()))
    return merged.ravel()[order].reshape(merged.shape)


def candidate_table(tower, knn: ContentKNN, users: list, recs: np.ndarray,
                    item_ids: np.ndarray) -> pd.DataFrame:
    """The same table as train_windows.export_candidates makes, but only in memory."""
    tt_score, cos = tower.score_items(users, recs), knn.score_items(users, recs)
    row, col = np.nonzero(recs >= 0)
    return pd.DataFrame({"user_id": np.asarray(users, dtype=object)[row],
                         "item_id": item_ids[recs[row, col]], "rank": (col + 1).astype(np.int32),
                         "tt_score": tt_score[row, col].astype(np.float32),
                         "content_cos": cos[row, col].astype(np.float32)})


def make_mix(prep: dict, tt: np.ndarray, tower, clues: TextClues, cfg: dict) -> np.ndarray:
    """Mixed lists for everyone in prep. The text model makes long lists first, as in step 3a: many
    products have the same text, and another length can break those ties differently."""
    n, share = cfg["ranker"]["n_candidates"], cfg["v2"]["step3b"]["text_share"]
    text = clues.knn.recommend(prep["user_ids"], max(n, *cfg["v2"]["list_sizes"]), prep["seen"])
    return mixed_lists(tt, text, tower, prep["user_ids"], n, share)


def t0_mix_table(prep: dict, mixed: np.ndarray, tower, knn: ContentKNN,
                 item_ids: np.ndarray) -> pd.DataFrame:
    """The mixed T0 lists of everyone with a correct product in them. The ranker learns nothing from
    the others. Finding these people in the MIXED lists also keeps those whose only correct product
    comes from the text model."""
    hit = np.array([bool(f) for f in cm.found_items(mixed, prep["targets"])])
    small, recs = cm.select_users(prep, mixed, hit)
    return candidate_table(tower, knn, small["user_ids"], recs, item_ids)


def list_row(window: str, name: str, people: str, recs: np.ndarray, prep: dict) -> dict:
    """One row of the list table: how many correct products can the ranker find in these lists?"""
    found = cm.found_items(recs, prep["targets"])
    return {"window": window, "list": name, "user_group": people, "people": len(found),
            "people_with_correct": sum(map(bool, found)),
            **{f"correct_{g}": sum(map(len, cm.in_group(found, prep["slice_of_item"], g)))
               for g in ("all", "cold", "longtail")}}


# ---------------------------------------------------------------------- B. clues
def add_text_clues(table: pd.DataFrame, clues: TextClues) -> pd.DataFrame:
    """The same table with the two new columns right after the 16 old ones."""
    new = clues.features(table["user_id"], table["item_id"])
    at = table.columns.get_loc(COOC_COLS[-1]) + 1
    for j, col in enumerate(EMBED_COLS):
        table.insert(at + j, col, new[col].to_numpy())
    return table


def signal_table(tables: dict) -> pd.DataFrame:
    """Are the new clues higher for correct candidates than for wrong ones? Missing values are left
    out of the averages."""
    return pd.DataFrame([
        {"training table": name, "candidates": kind, "rows": int((t["y"] == y).sum()),
         **{f"mean_{c}": float(t.loc[t["y"] == y, c].astype(np.float64).mean()) for c in EMBED_COLS}}
        for name, t in tables.items() for kind, y in (("correct", 1), ("wrong", 0))])


# ---------------------------------------------------------------------- C. train
def train_recipes(recipes: dict, seeds: list[int], cfg: dict) -> dict:
    """recipes: {run: (training table, columns)}. Returns {(run, seed): (ranker, its columns)}.

    The seed also chooses the hold-out people, so runs with the same table share them."""
    rankers = {}
    for seed in seeds:
        for run, (table, cols) in recipes.items():
            model, _ = train_ranker(table, dict(cfg, seed=seed), feature_cols=cols)
            rankers[(run, seed)] = (model, cols)
        print(f"Seed {seed}: trees used "
              + ", ".join(f"{run} {av.trees_used(rankers[(run, seed)][0])}" for run in recipes) + ".")
    return rankers


# ---------------------------------------------------------------------- D. compare
def pairs_to_compare(n: int) -> list[tuple[str, str]]:
    old, text, mix = averages_of(n)
    return [(text, VERSION_1), (text, old), (mix, VERSION_1), (mix, old), (mix, text)]


def seed_table(results: dict, seeds: list[int], runs: list[str], k: int) -> pd.DataFrame:
    """One row per seed with overall and cold NDCG@k of each single ranker, then average and std."""
    rows = [{"seed": seed, **{f"{name}_{run}": cc.ndcg(results[(run, seed)], group, k)
                              for name, group in (("overall", "all"), ("cold", "cold"))
                              for run in runs}} for seed in seeds]
    return av.with_average_and_std(pd.DataFrame(rows))


def average_importance(rankers: dict, averages: dict) -> pd.DataFrame:
    """Rows: clues. Columns: averaged runs. Each value: the mean share of total gain over the
    rankers; NaN = the run does not have this clue."""
    out = {}
    for name, keys in averages.items():
        shares = [feature_importance(*rankers[key]).set_index("feature")["share"] for key in keys]
        out[name] = pd.concat(shares, axis=1).mean(axis=1)
    return pd.DataFrame(out).reindex(list(TEXT_COLS))


def with_text_counts(table: pd.DataFrame, run: str, counts: dict, metric: str,
                     n_users: dict) -> pd.DataFrame:
    """The long table plus one row per item group: products from after the first Two-Tower ones."""
    rows = pd.DataFrame([{"kind": "count", "run": run, "item_group": g, "user_group": "choose",
                          "metric": metric, "n_users": n_users.get(g, 0), "value": late,
                          "unstable": n_users.get(g, 0) < UNSTABLE_BELOW}
                         for g, (_, late) in counts.items()])
    return pd.concat([table, rows], ignore_index=True)[list(table.columns)]


# ---------------------------------------------------------------------- E. decision
def by_pair(diffs: pd.DataFrame, n: int, k: int) -> pd.DataFrame:
    """The NDCG@k differences, indexed by run, against, item_group. A row that is absent or not
    complete becomes NaN, and NaN never passes."""
    d = diffs[diffs["metric"] == f"NDCG@{k}"].set_index(["run", "against", "item_group"])
    d = d[["value", "ci_lo", "ci_hi"]].astype(float)
    d = d.reindex(pd.MultiIndex.from_tuples(
        [(a, b, g) for a, b in pairs_to_compare(n) for g in ("all", "cold", "longtail")],
        names=d.index.names))
    return d.where(d.notna().all(axis=1), np.nan)


def pick_text_run(diffs: pd.DataFrame, n: int, k: int) -> tuple[str, list[str]]:
    """The decision rule. Returns (run, reasons in plain words).

    diffs: columns run, against, item_group, metric, value, ci_lo, ci_hi.
    A new run passes if, against BOTH version_1 and avg_cooc, its overall NDCG@k is clearly higher
    (95% CI above 0) and its cold NDCG@k is not clearly lower (95% CI not fully below 0).
    1. Only one passes: pick it.
    2. Both pass: avg_mix only if its overall NDCG@k is clearly higher than that of avg_text,
       otherwise avg_text, the simpler one.
    3. None passes: avg_cooc stays.
    A missing number never passes.
    """
    old, text, mix = averages_of(n)
    d, passed, why = by_pair(diffs, n, k), [], []
    for run in (text, mix):
        ok, notes = cl.passes_against(d, run, (VERSION_1, old))
        why.append(f"{run}: {'PASS' if ok else 'FAIL'}. NDCG@{k} {'; '.join(notes)}.")
        if ok:
            passed.append(run)
    if not passed:
        return old, [*why, f"No new run passed, so {old} stays."]
    if len(passed) == 1:
        return passed[0], [*why, f"Only {passed[0]} passed, so it wins."]
    r = d.loc[(mix, text, "all")]
    better = bool(r["ci_lo"] > 0)
    return (mix if better else text), [
        *why, f"Both passed. {mix} against {text}: overall {cl.ci_text(r)} is "
        + ("clearly higher, so the mixed lists win." if better
           else f"not clearly higher, so the simpler {text} wins.")]


def small_group_gains(diffs: pd.DataFrame, n: int, k: int) -> list[str]:
    """Clear gains (95% CI above 0) for brand-new or long-tail products. Information only."""
    d, users = by_pair(diffs, n, k), diffs.set_index(["run", "against", "item_group"])["n_users"]
    lines = []
    for run, other in pairs_to_compare(n):
        for g, words in SMALL_GROUPS.items():
            r = d.loc[(run, other, g)]
            if r["ci_lo"] > 0:
                few = int(users.loc[[(run, other, g)]].iloc[0])
                lines.append(f"{run} is clearly better than {other} for {words} products: "
                             f"{cl.ci_text(r)}" + (f" (UNSTABLE: only {few:,} people)"
                                                   if few < UNSTABLE_BELOW else "") + ".")
    return lines


# ---------------------------------------------------------------------- summary
def print_summary(results: dict, counts: dict, from_text: int, trees: dict, pick: str, gains: list,
                  n: int, first: int, k: int) -> None:
    old, text, mix = averages_of(n)
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We looked at the final top {k} of {results[VERSION_1].n_users['all']:,} people.")
    for name in results:
        print(f"- {name}: {counts[name]['all'][0]:,} correct products reached the top {k}"
              + (f", {from_text:,} of them from outside the Two-Tower's first {first}."
                 if name == mix else "."))
    if pick == old:
        print(f"- Pick: {pick}. Neither new run passed the rule, so nothing changes.")
    elif pick == text:
        print(f"- Pick: {pick}. The two new clues make the top {k} clearly better, and brand-new "
              f"products are not clearly worse. The candidates stay as they are.")
    else:
        print(f"- Pick: {pick}. The two new clues together with candidates from the text model make "
              f"the top {k} clearly better, and brand-new products are not clearly worse.")
    if gains:
        print("- There are clear gains for brand-new or long-tail products (see above). They are "
              "information only and did not decide the pick.")
    print("- Price: an average must score every product with all its trees ("
          + ", ".join(f"{name}: {t:,}" for name, t in trees.items()) + ").")
    print("- Be careful: earlier steps used the same people, and two new runs had a chance to pass. So "
          "a good result may partly be luck. The check group has to confirm it at the end of version 2.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS) -> dict:
    """published: folder with the version 1 tables. published, expect_users: None skips that version 1
    check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, seeds, n = cfg["v2"], cfg["v2"]["step2b"]["ranker_seeds"], cfg["ranker"]["n_candidates"]
    k, k_ret, share = cfg["eval"]["k_rank"], cfg["eval"]["k_retrieval"], v2["step3b"]["text_share"]
    first, width = n - round(n * share), max(n, k_ret)
    cooc_name, text_name, mix_name = cc.cooc_run(n), text_run(n), mix_run(n)
    old, text, mix = averages_of(n)
    art = Path(artifacts)
    v2_dir = art / v2["artifacts_subdir"]
    out_dir, out_reports = v2_dir / "step3b", Path(reports or v2["reports_dir"])
    check_t0_file(v2_dir / "models", cfg)                # stop now, not after the slow loading
    check_vector_files(v2_dir / "step3a")
    set_seed(cfg["seed"])

    loaded = cc.load_step_1b(interim, artifacts, cfg, published, expect_users, out_reports, "3b")
    data, prep, v1_recs, v1_tt, tt = (loaded[x] for x in ("data", "prep", "v1_recs", "v1_tt", "tt"))
    parts, t0_path = loaded["parts"], loaded["t0_path"]
    del loaded
    inter, items, common = data["inter"], data["items"], data["common"]
    users, item_index = prep["user_ids"], common["item_index"]
    item_ids = item_ids_of(item_index)
    with cc.called_step("3b", "steps 1b and 2b"):
        saved = pm.read_top100(v2_dir / "step2b" / f"top100_{old}.npz", users)
    print(f"The step 2b list of {old} is there, for the same people.")
    vectors, info = load_vectors(v2_dir / "step3a", items, item_index, v2["step3a"])

    tower = load_t0_tower(data, cfg, v2_dir / "models")
    prep0 = rp.prepare_window(inter, items, item_index, common["cutoffs"], tw.CAND_WINDOWS["T0"], cfg,
                              cut_name="T0")
    # The same length as in step 1b, so that equal scores are cut off in the same way.
    tt0 = tower.recommend(prep0["user_ids"], max(*v2["step1b"]["list_sizes"], k_ret), prep0["seen"])
    check_t0_lists(tt0, prep0["user_ids"], t0_path, n, item_index)

    print("\n=== B. The lists and the new clues ===")
    clues = TextClues(vectors, inter, items, window="T0", **common)
    knn = ContentKNN().fit(inter, items, window="T0", content=data["content"]["T0"], **common)
    mixed0 = make_mix(prep0, tt0, tower, clues, cfg)
    mix_t0 = t0_mix_table(prep0, mixed0, tower, knn, item_ids)
    lists = [list_row("T0", "two_tower", "all", tt0[:, :n], prep0),
             list_row("T0", "mixed", "all", mixed0, prep0)]
    del tower, knn, prep0, tt0, mixed0
    tw.free_memory()
    cooc, tables = cc.fit_cooccurrence(data, "T0", cfg), {}
    for name, source in ((text, t0_path), (mix, mix_t0)):
        print(f"\n--- Training table of {name}{f' and {old}' if name == text else ''} ---")
        tables[name] = add_text_clues(cc.add_clues(cl.t0_table(data, source, n, cfg), cooc), clues)
    del clues, cooc

    print(f"\n--- The lists of the choose group as of {CUT} ---")
    tower, ckpt = cm.load_two_tower(inter, items, common, cfg, art)
    check_t1_scores(tower, parts, tt, n)
    clues = TextClues(vectors, inter, items, window=CUT, **common)
    knn = ContentKNN().fit(inter, items, window=CUT, content=data["content"][CUT], **common)
    mixed = make_mix(prep, tt, tower, clues, cfg)
    lists += [list_row(CUT, "two_tower", "choose", tt[:, :n], prep),
              list_row(CUT, "mixed", "choose", mixed, prep)]
    mix_parts, s = [], 0
    for _, block in parts:
        mix_parts.append((candidate_table(tower, knn, block, mixed[s:s + len(block)], item_ids), block))
        s += len(block)
    del tower, knn, vectors
    tw.free_memory()                                     # the GPU is not needed any more

    lists = pd.DataFrame(lists)
    print(f"\n=== What the ranker can find in the lists of {n} ===")
    print(f"mixed = {first} products from the Two-Tower and {n - first} from the new text model.")
    print(lists.to_string(index=False))
    signal = signal_table(tables)
    print("\nDo the new clues carry a signal? T0 candidates, before any training:")
    print(signal.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("The clues can help if the numbers for correct candidates are higher than for wrong ones.")

    print(f"\n=== C. Train and score (XGBoost {xgboost.__version__}, CPU) ===")
    recipes = {cooc_name: (tables[text], cc.ALL_COLS), text_name: (tables[text], TEXT_COLS),
               mix_name: (tables[mix], TEXT_COLS)}
    rankers = train_recipes(recipes, seeds, cfg)
    del tables, recipes
    averages = {av.avg_run(r): [(r, s) for s in seeds] for r in (cooc_name, text_name, mix_name)}
    cooc, scored = cc.fit_cooccurrence(data, CUT, cfg), {}

    def score(names, source):
        keys = {name: averages[name] for name in names}
        mine = {key: rankers[key] for group in keys.values() for key in group}
        scored.update(cc.score_all(mine, data, cooc, source, n, width, keys,
                                   more_clues=lambda table: add_text_clues(table, clues)))
    print(f"\n--- Two-Tower lists: {old} and {text} ---")
    score((old, text), parts)
    saved_result = cl.quiet_evaluate(saved, prep, cfg)
    differ = cc.check_same_as_saved(scored[old], saved, cl.quiet_evaluate(scored[old], prep, cfg),
                                    saved_result, old, k, "2b")
    print(f"\n--- Mixed lists: {mix} ---")
    score((mix,), mix_parts)
    out_dir.mkdir(parents=True, exist_ok=True)           # nothing is saved before this line
    for name in (text, mix):
        for r, seed in averages[name]:
            rankers[(r, seed)][0].save_model(out_dir / f"ranker_{r}_seed{seed}.json")
        # recs = positions in artifacts/features/item_index.json, -1 = no product
        np.savez_compressed(out_dir / f"top100_{name}.npz", user_ids=np.array(users, dtype=str),
                            recs=scored[name][:, :pm.SAVED].astype(np.int32))
    mix_t0.to_parquet(out_dir / "candidates_mix_T0.parquet", index=False)
    pd.concat([t for t, _ in mix_parts], ignore_index=True).to_parquet(
        out_dir / f"candidates_mix_{CUT}.parquet", index=False)
    del mix_t0, mix_parts

    print("\n=== D. Compare ===")
    recs = {TWO_TOWER: tt[:, :k_ret], VERSION_1: v1_recs, old: saved, text: scored[text],
            mix: scored[mix]}
    results = {name: saved_result if name == old else cl.quiet_evaluate(r, prep, cfg)
               for name, r in recs.items()}
    n_catalog = len(split.eligible_catalog(items, common["cutoffs"], WINDOW))
    beyond = {name: beyond_accuracy(r, CUT, prep["cold_mask"], n_catalog, k=k,
                                    features_dir=common["features_dir"])
              for name, r in recs.items()}
    counts = {name: cl.top_k_counts(r, v1_tt if name == VERSION_1 else tt, prep, k, n)
              for name, r in recs.items()}
    diffs = cl.difference_table(results, pairs_to_compare(n))
    cl.print_comparison(results, diffs, counts, beyond, k, n)
    print("Diversity is measured with the old text vectors, as in the earlier steps.")
    from_text = cl.top_k_counts(recs[mix], tt, prep, k, first)
    print(f"\n=== Correct products in the top {k} of {mix} that are not in the Two-Tower's first "
          f"{first} ===")
    print(", ".join(f"{g}: {late:,} of {total:,}" for g, (total, late) in from_text.items()))

    by_seed = {key: cl.quiet_evaluate(scored[key], prep, cfg)
               for keys in averages.values() for key in keys}
    seed_rows = seed_table(by_seed, seeds, [cooc_name, text_name, mix_name], k)
    print(f"\n=== NDCG@{k} of the single rankers, one row per seed ===")
    print(seed_rows.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    importance = average_importance(rankers, averages)
    print(f"\n=== Feature importance (share of total gain, average of {len(seeds)} rankers) ===")
    print(importance.sort_values(mix, ascending=False, kind="stable").to_string(
        float_format=lambda x: f"{x:.4f}", na_rep="-"))
    trees = {name: sum(av.trees_used(rankers[key][0]) for key in keys)
             for name, keys in averages.items()}
    print("\n=== Trees in each average (more trees make the API slower) ===")
    for name, total in trees.items():
        print(f"{name}: {total:,} trees in {len(seeds)} rankers.")

    print("\n=== E. Decision rule ===")
    pick, why = pick_text_run(diffs, n, k)
    print("\n".join([*why, f"Pick: {pick}."]))
    gains = small_group_gains(diffs, n, k)
    print(f"\nInformation only, not part of the rule: clear NDCG@{k} gains for brand-new or long-tail "
          f"products.")
    print("\n".join(gains or ["There are none."]))

    choice = {"pick": pick, "why": why, "information_only": gains, "window": WINDOW,
              "user_group": "choose", "n_users": len(users), "settings": v2,
              "ranker_params": cfg["ranker"]["params"],
              "features": {name: list(rankers[keys[0]][1]) for name, keys in averages.items()},
              "signal": signal.to_dict("records"), "trees": trees,
              "feature_importance": {name: importance[name].dropna().to_dict() for name in averages},
              "people_with_another_list_in_safety_check": differ, "text_vectors": info,
              "t1_checkpoint": ckpt.relative_to(art).as_posix(), "seed": cfg["seed"],
              "xgboost_version": xgboost.__version__, "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "text_vectors.csv", out_reports / "text_vectors_seeds.csv",
           out_reports / "text_vectors_lists.csv", out_dir / "text_vectors_choice.json"]
    long = with_text_counts(cl.long_table(results, diffs, counts, beyond, k, n), mix, from_text,
                            f"correct_in_top{k}_not_in_two_tower_first_{first}", results[mix].n_users)
    for path, t in zip(out, (long, seed_rows, lists)):
        t.to_csv(path, index=False)
    out[3].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(results, counts, from_text["all"][1], trees, pick, gains, n, first, k)
    return {"table": long, "seeds": seed_rows, "lists": lists, "choice": choice, "recs": recs,
            "scored": scored, "tt": tt, "mixed": mixed, "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Language model text vectors for the ranker and its "
                                             "candidates (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
