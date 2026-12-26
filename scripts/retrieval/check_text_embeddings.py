"""Version 2, step 3a: does a language model describe products better than TF-IDF?

Usage:  python scripts/retrieval/check_text_embeddings.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml and the files step 1b saved. Trains nothing. The first run
needs a GPU and `pip install sentence-transformers`; later runs use the saved vectors again.

Plain words
-----------
* text vector = the numbers that describe a product's text. Today: TF-IDF + SVD, which compares words.
  New: a small language model, which compares meaning (data/text_embeddings.py).
* ContentKNN = the simple model that recommends products whose text is similar to what a person liked.
* Only one thing changes: the text vectors. Same text, same ContentKNN, same people, same catalog.
* Models: tfidf_knn (today's vectors as of T1) and embed_knn (the new vectors).
* Recall@100 = the share of a person's correct products that is in their list of 100.

This is a cheap check before anything expensive is trained again. The rule (go_to_step_3b) was fixed
before any result was seen. Never change it afterwards.

Steps: (A) load and check version 1 and the step 1b files, (B) make or load the new vectors,
(C) compare, (D) decide, (E) information only: the mixed lists of step 1a again.
Outputs: {reports}/text_embeddings.csv, text_embeddings_mix.csv and, in {artifacts}/v2/step3a/,
text_embeddings.npy, text_embeddings.json and text_embeddings_choice.json.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import text_embeddings as te
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.models.content_knn import ContentKNN
from novarec.utils.seed import set_seed
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.retrieval import check_candidate_mix as cm
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw

WINDOW, CUT = cm.WINDOW, cm.CUT                          # validation, T1
TFIDF, EMBED = "tfidf_knn", "embed_knn"
RULE_GROUPS = ("all", "cold", "longtail")
GROUP_NAMES = {"all": "all products", "cold": "brand-new products", "longtail": "long-tail products"}
GO, STOP = "go_to_step_3b", "stop_step_3"
N_EXAMPLES, N_NEAREST = 5, 3


# ---------------------------------------------------------------------- A. settings
def check_settings(cfg: dict) -> None:
    v2, s = cfg["v2"], cfg["v2"]["step3a"]
    if not 0 < s["mix_share"] <= 1:
        raise ValueError(f"v2.step3a.mix_share must be above 0 and at most 1, got {s['mix_share']}")
    if max(v2["list_sizes"]) > max(v2["step1b"]["list_sizes"]):
        raise ValueError(f"step 1b must have saved lists of at least {max(v2['list_sizes'])} products")


# ---------------------------------------------------------------------- B. examples
def nearest(knn: ContentKNN, row: int, k: int) -> list[tuple[int, float]]:
    """(row, cosine) of the k catalog products closest to a product, best first, never itself.
    Empty if the product has no vector."""
    if not knn.content[row].any():
        return []
    cos = knn.catalog_vecs @ knn.content[row]
    cos[knn.catalog_idx == row] = -np.inf
    best = np.argsort(-cos, kind="stable")[:k]
    return [(int(knn.catalog_idx[j]), float(cos[j])) for j in best if np.isfinite(cos[j])]


def print_examples(models: dict, texts: list[str], cold_mask: np.ndarray, seed: int) -> None:
    """A few random brand-new products with their nearest products by the old and the new vectors."""
    catalog = np.sort(models[TFIDF].catalog_idx)
    pool = [i for i in catalog if cold_mask[i] and texts[i]]
    picks = np.random.default_rng(seed).choice(pool, min(N_EXAMPLES, len(pool)), replace=False)

    def short(i):
        text = " ".join(texts[i].split())
        return text[:90] + ("..." if len(text) > 90 else "")
    print(f"\n{len(picks)} random brand-new products and their {N_NEAREST} nearest products (in "
          f"brackets: similarity, 1 = same direction; do not compare it between the two methods):")
    for i in picks:
        print(f"\n* {short(i)}")
        for name, label in ((TFIDF, "old vectors"), (EMBED, "new vectors")):
            print(f"  {label}:")
            near = nearest(models[name], i, N_NEAREST)
            for j, cos in near:
                print(f"    ({cos:.2f}) {short(j)}")
            if not near:
                print("    none: this method knows none of its words")


# ---------------------------------------------------------------------- C. compare
def print_comparison(results: dict, diffs: pd.DataFrame, counts: dict, k: int) -> None:
    print("\n=== Results (choose group), mean [95% CI] ===")
    t = rb.results_table({name: {"res": r} for name, r in results.items()})
    t["unstable"] = t["n_users"] < UNSTABLE_BELOW
    print(rb.pretty(t).to_string(index=False))
    print(f"\n=== Paired difference, {EMBED} minus {TFIDF} [95% CI] ===")
    show = diffs[["item_group", "metric", "n_users"]].copy()
    show["difference"] = [cl.ci_text(r) for r in diffs.itertuples()]
    print(show.to_string(index=False))
    print(f"\n=== Correct products in the top {k} (in brackets: the Two-Tower misses them in its "
          f"top {k}) ===")
    print(pd.DataFrame({name: {g: f"{a:,} ({b:,})" for g, (a, b) in c.items()}
                        for name, c in counts.items()}).T.to_string())
    weak = t.loc[t["unstable"], "slice"].unique()
    if len(weak):
        print(f"UNSTABLE (fewer than {UNSTABLE_BELOW:,} users): {', '.join(weak)}")


# ---------------------------------------------------------------------- D. decision
def go_to_step_3b(diffs: pd.DataFrame, k: int) -> tuple[str, list[str]]:
    """The decision rule, on Recall@k of embed_knn minus tfidf_knn. Returns (GO or STOP, reasons).

    diffs: columns item_group, metric, value, ci_lo, ci_hi. GO only if both are true:
    1. clearly higher (95% CI above 0) for cold OR long-tail products,
    2. not clearly lower (95% CI not fully below 0) for all, cold AND long-tail products.
    A missing number (NaN or no row) never passes: that group is neither higher nor safe.
    """
    d = diffs[diffs["metric"] == f"Recall@{k}"].set_index("item_group")
    d = d[["value", "ci_lo", "ci_hi"]].astype(float).reindex(list(RULE_GROUPS))
    known = d.notna().all(axis=1)
    higher, safe = known & (d["ci_lo"] > 0), known & (d["ci_hi"] >= 0)
    better = bool(higher["cold"] or higher["longtail"])

    def part(g, words):
        return (f"{GROUP_NAMES[g]} {cl.ci_text(d.loc[g])}: "
                f"{words if known[g] else 'a number is missing'}")
    why = [f"1. Clearly higher for brand-new or long-tail products: {'PASS' if better else 'FAIL'}. "
           + "; ".join(part(g, "clearly higher" if higher[g] else "not clearly higher")
                       for g in ("cold", "longtail")) + ".",
           f"2. Not clearly lower anywhere: {'PASS' if safe.all() else 'FAIL'}. "
           + "; ".join(part(g, "not clearly lower" if safe[g] else "clearly lower")
                       for g in RULE_GROUPS) + "."]
    return (GO if better and safe.all() else STOP), why


# ---------------------------------------------------------------------- E. mixed lists
def mix_table(tt: np.ndarray, lists: dict, prep: dict, cfg: dict) -> pd.DataFrame:
    """The step 1a table for Two-Tower lists with a share of each second list (tfidf_knn, embed_knn)."""
    v2 = cfg["v2"]
    shares = dict(cfg, v2=dict(v2, knn_shares=[0.0, v2["step3a"]["mix_share"]]))
    parts = [cm.score_mixes(tt, recs, prep, shares).rename(columns={"knn_share": "second_share"})
             .assign(second_list=name) for name, recs in lists.items()]
    t = pd.concat(parts, ignore_index=True)
    return t[["second_list", *t.columns.drop("second_list")]]


def print_mix(table: pd.DataFrame, share: float) -> None:
    """One row per list size and item group: the Two-Tower alone, then both mixes side by side."""
    t = table.set_index(["second_list", "second_share", "list_size", "item_group"])
    rows = []
    for n in sorted(table["list_size"].unique()):
        for g in RULE_GROUPS:
            base = t.loc[(TFIDF, 0.0, n, g)]
            row = {"list": n, "items": g, "users": f"{base['n_users']:,}",
                   "Two-Tower alone": f"{base['recall']:.4f}"}
            for name in (TFIDF, EMBED):
                r = t.loc[(name, share, n, g)]
                row[f"with {name}: Recall, difference [95% CI]"] = (
                    f"{r['recall']:.4f}, {r['diff']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]")
                row[f"correct, {name}"] = f"{r['correct_found']:,}"
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("The difference is against the Two-Tower alone at the same list size.")


# ---------------------------------------------------------------------- summary
def print_summary(results: dict, counts: dict, decision: str, k: int) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    print(f"- We compared the lists of {k} products of {results[TFIDF].n_users['all']:,} people.")
    for name in (TFIDF, EMBED):
        c = counts[name]
        print(f"- {name}: {c['all'][0]:,} correct products, {c['cold'][0]:,} of them brand-new and "
              f"{c['longtail'][0]:,} long-tail. The Two-Tower misses {c['all'][1]:,} of them.")
    if decision == GO:
        print("- Decision: go on to step 3b. The new text vectors are clearly better for brand-new or "
              "long-tail products, and not clearly worse for any group in the rule.")
        print("- This does NOT yet prove that the final top 10 is better: only the simple model "
              "ContentKNN was tested.")
    else:
        print("- Decision: step 3 stops here. The new text vectors did not pass the rule, so we keep "
              "TF-IDF.")
    print("- Be careful: earlier steps used the same people, and the rule has two chances to pass "
          "(brand-new or long-tail). So a good result may partly be luck. The check group has to "
          "confirm it at the end of version 2.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, published=ROOT / "reports",
        expect_users: int | None = cm.EXPECTED_USERS, expect_knn: dict | None = cm.EXPECTED_KNN,
        load_model=None) -> dict:
    """published: folder with the version 1 tables. published, expect_*: None skips that version 1
    check (toy tests only). load_model: None = the real language model, which needs a GPU."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    check_settings(cfg)
    v2, s3a, k = cfg["v2"], cfg["v2"]["step3a"], cfg["eval"]["k_retrieval"]
    out_dir = Path(artifacts) / v2["artifacts_subdir"] / "step3a"
    out_reports = Path(reports or v2["reports_dir"])
    if not te.both_saved(out_dir) and load_model is None:
        te.check_ready()                                 # stop now, not after the slow loading
    set_seed(cfg["seed"])

    loaded = cc.load_step_1b(interim, artifacts, cfg, published, expect_users, out_reports, "3a")
    data, prep, tt = (loaded[x] for x in ("data", "prep", "tt"))
    del loaded
    inter, items, common = data["inter"], data["items"], data["common"]
    users, item_index = prep["user_ids"], common["item_index"]
    models = {TFIDF: ContentKNN().fit(inter, items, window=CUT, content=data["content"][CUT],
                                      **common)}
    if expect_knn is not None:                           # all users, but only published numbers
        everyone = rp.prepare_window(inter, items, item_index, common["cutoffs"], WINDOW, cfg)
        cm.check_knn(models[TFIDF], everyone, cfg, expect_knn)
        del everyone                                     # from here on: the choose group only

    print("\n=== B. The new text vectors ===")
    ids, texts = te.product_texts(items, item_index)
    settings = {key: s3a[key] for key in ("text_model", "max_word_pieces", "batch_size")}
    vectors, info, again = te.saved_or_new(out_dir, ids, texts, settings,
                                           load_model or te.load_text_model)
    print(f"{'Used the saved vectors in' if again else 'Saved new vectors in'} {out_dir}.")
    print(f"Model {info['text_model']}, version {info['model_version'] or 'unknown'}: "
          f"{info['n_products']:,} products, {info['dims']} numbers each.")
    print(f"{info['n_empty_text']:,} products have empty text. {info['n_cut_off']:,} texts "
          f"({info['n_cut_off'] / len(ids):.1%} of all products) are longer than "
          f"{info['max_word_pieces']} word pieces, so their end is cut off.")
    models[EMBED] = ContentKNN().fit(inter, items, window=CUT, content=vectors, **common)
    del vectors
    print_examples(models, texts, prep["cold_mask"], cfg["seed"])

    print("\n=== C. Compare ===")
    # Exactly k products, as in version 1: a longer list can break ties differently.
    recs = {name: m.recommend(users, k, prep["seen"]) for name, m in models.items()}
    results = {name: cl.quiet_evaluate(r, prep, cfg) for name, r in recs.items()}
    diffs = cl.difference_table(results, [(EMBED, TFIDF)])
    counts = {name: cl.top_k_counts(r, tt, prep, k, k) for name, r in recs.items()}
    print_comparison(results, diffs, counts, k)

    print("\n=== D. Decision rule ===")
    decision, why = go_to_step_3b(diffs, k)
    print("\n".join([*why, f"Decision: {decision}."]))

    print("\n=== E. Information only: the mixed lists of step 1a again ===")
    print(f"This part never changes the decision. {s3a['mix_share']:.0%} of each list comes from the "
          f"second model, the rest from the Two-Tower.\n")
    n_max = max(v2["list_sizes"])
    longer = {name: m.recommend(users, n_max, prep["seen"]) for name, m in models.items()}
    mix = mix_table(tt, longer, prep, cfg)
    print_mix(mix, s3a["mix_share"])

    table = cl.long_table(results, diffs, counts, {name: {} for name in results}, k, k)
    table["metric"] = table["metric"].replace(f"correct_in_top{k}_from_{k + 1}_on",
                                              f"correct_in_top{k}_missed_by_two_tower")
    choice = {"decision": decision, "why": why, "window": WINDOW, "user_group": "choose",
              "n_users": len(users), "settings": v2, "text_vectors": info, "seed": cfg["seed"],
              "git_commit": current_commit()}
    out_reports.mkdir(parents=True, exist_ok=True)
    out = [out_reports / "text_embeddings.csv", out_reports / "text_embeddings_mix.csv",
           out_dir / "text_embeddings_choice.json"]
    table.to_csv(out[0], index=False)
    mix.to_csv(out[1], index=False)
    out[2].write_text(json.dumps(choice, indent=2))
    print("\n" + "\n".join(f"Saved {p}" for p in out))
    print_summary(results, counts, decision, k)
    return {"table": table, "mix": mix, "choice": choice, "recs": recs, "longer": longer, "tt": tt,
            "prep": prep}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Language model text vectors against TF-IDF in "
                                             "ContentKNN (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
