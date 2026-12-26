"""Version 2, step 1a: does a longer or mixed shortlist find more correct products?

Usage:  python scripts/retrieval/check_candidate_mix.py [--interim data/interim]
                                     [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml. Trains nothing: it loads the T1 Two-Tower and counts.

Plain words
-----------
* shortlist = the products per person that the ranker may choose from. Version 1 uses 100, all from
  the Two-Tower. Here: 100, 200 or 500, with a part ("share") from ContentKNN.
* correct product = a product the person liked in the validation window (same rule as version 1).
* Recall@n = the share of a person's correct products that is in their list of n.
* choose / check = two fixed halves of the validation users. Only the choose half is reported here;
  the check half is left alone until the end of version 2.

Steps: repeat known version 1 numbers on all validation users and stop if they do not match; then
score every list size and share on the choose half; then pick a share per list size (pick_share).
Outputs: {reports}/candidate_mix.csv and {artifacts}/v2/candidate_mix_choice.json.
Validation window only. There is deliberately no option for the test window.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.eval.evaluate import UNSTABLE_BELOW, compare, evaluate
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.models.merge import merge_lists
from novarec.models.two_tower import TwoTower
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation.final_test import current_commit
from scripts.retrieval import run_ablation as ra
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw

WINDOW = "validation"
CUT = rp.WINDOWS[WINDOW]                                 # T1
# Published version 1 numbers on all validation users. Another GPU or library version can move a few
# tied products, so small differences are allowed.
EXPECTED_USERS = 43_584                                  # exact: comes from the data alone
EXPECTED_HITS = {100: 3371, 200: 4940, 500: 7711}        # reports/candidate_report.csv
HITS_TOL = 10                                            # users
EXPECTED_KNN = {"all": 0.0146, "cold": 0.0227}           # Recall@100, reports/val_two_tower.csv
KNN_TOL = 0.0005


# ---------------------------------------------------------------------- safety checks
def check_values(title: str, expected: dict, actual: dict, tol: float) -> None:
    """Print expected, actual and difference for every value; stop if one is off by more than tol."""
    print(f"\nSafety check: {title}. Allowed difference: {tol:g}")
    bad = []
    for name, exp in expected.items():
        got, diff = actual[name], actual[name] - exp
        ok = abs(diff) <= tol + 1e-12                    # tiny slack for float rounding
        num = (lambda x, s="": f"{x:{s},}") if isinstance(exp, int) else \
            (lambda x, s="": f"{x:{s}.6f}")
        print(f"  {name}: expected {num(exp)}, actual {num(got)}, difference {num(diff, '+')}"
              f"  {'ok' if ok else 'TOO FAR'}")
        if not ok:
            bad.append(str(name))
    if bad:
        raise SystemExit(f"STOP: {title}: {', '.join(bad)} differ too much from version 1. Nothing "
                         f"was saved. Check the checkpoint and the data.")
    print("  PASS")


def found_items(recs: np.ndarray, targets: list) -> list[set]:
    """The correct items in each user's list."""
    return [t & set(r.tolist()) for t, r in zip(targets, recs)]


def check_two_tower(recs, prep, cfg, tuning_csv, expect_hits) -> None:
    if tuning_csv is not None:
        res = evaluate(recs[:, :cfg["eval"]["k_retrieval"]], prep["targets"],
                       prep["slice_of_item"], cfg, user_ids=prep["user_ids"])
        run_name = Path(cfg["final"]["t1_checkpoint"]).parent.name
        tw.check_t1(res, Path(tuning_csv), run_name)
    if expect_hits is not None:
        hits = {k: sum(map(bool, found_items(recs[:, :k], prep["targets"]))) for k in expect_hits}
        check_values("users with a correct item in their Two-Tower top 100 / 200 / 500",
                     expect_hits, hits, HITS_TOL)


def check_knn(knn, prep, cfg, expect_knn) -> None:
    """Asks for exactly k_retrieval items, as version 1 did: many products have identical vectors,
    and cutting a longer list can break those ties differently."""
    if expect_knn is None:
        return
    k = cfg["eval"]["k_retrieval"]
    res = evaluate(knn.recommend(prep["user_ids"], k, prep["seen"]), prep["targets"],
                   prep["slice_of_item"], cfg, user_ids=prep["user_ids"])
    t = res.table[res.table["metric"] == f"Recall@{k}"].set_index("slice")["mean"]
    check_values(f"ContentKNN Recall@{k}", expect_knn, {s: float(t[s]) for s in expect_knn},
                 KNN_TOL)


# ---------------------------------------------------------------------- models
def load_two_tower(inter, items, common: dict, cfg: dict, art: Path) -> tuple[TwoTower, Path]:
    """The T1 Two-Tower, read only. Returns (model, checkpoint used)."""
    path = art / "final" / f"two_tower_{CUT}.pt"
    if ra._read(path) is None:
        fallback = art / cfg["final"]["t1_checkpoint"]
        print(f"NOTE: {path} is missing or unreadable. Using {fallback} instead.")
        if fallback.name != path.name or ra._read(fallback) is None:
            raise SystemExit(f"STOP: {fallback} (final.t1_checkpoint) is not a readable "
                             f"{path.name} file either.")
        path = fallback
    epochs = int(cfg["final"]["fixed_epochs"])
    params = dict(cfg["models"]["two_tower"], epochs=epochs)
    model = TwoTower().fit(inter, items, window=CUT, params=params, ckpt_dir=path.parent,
                           from_checkpoint=True, **common)       # raises if the settings differ
    if model.best_epoch + 1 != epochs:
        raise SystemExit(f"STOP: {path} is from epoch {model.best_epoch + 1}, but "
                         f"final.fixed_epochs is {epochs}.")
    return model, path


# ---------------------------------------------------------------------- scoring
def select_users(prep: dict, recs: np.ndarray, mask: np.ndarray):
    """(prep, recs) for the users in mask only."""
    pick = np.flatnonzero(mask)
    small = dict(prep, user_ids=[prep["user_ids"][j] for j in pick],
                 targets=[prep["targets"][j] for j in pick])
    return small, recs[pick]


def in_group(found: list[set], slice_of_item: dict, group: str) -> list[set]:
    """Keep only the items of one item group (all, cold, longtail, ...)."""
    if group == "all":
        return found
    return [{i for i in f if slice_of_item.get(i) == group} for f in found]


def score_mixes(tt: np.ndarray, knn: np.ndarray, prep: dict, cfg: dict) -> pd.DataFrame:
    """One row per list size, share and item group. Differences are against share 0, same size."""
    sl, rows = prep["slice_of_item"], []
    for n in cfg["v2"]["list_sizes"]:
        cfg_n = dict(cfg, eval=dict(cfg["eval"], k_retrieval=n))
        base = base_found = None
        for share in sorted(cfg["v2"]["knn_shares"]):            # share 0 comes first
            recs = merge_lists(tt, knn, n, share)
            with contextlib.redirect_stdout(io.StringIO()):      # same user counts every time
                res = evaluate(recs, prep["targets"], sl, cfg_n, user_ids=prep["user_ids"])
            found = found_items(recs, prep["targets"])
            if share == 0:
                base, base_found = res, found
            new = [f - b for f, b in zip(found, base_found)]
            metric = f"Recall@{n}"
            t = res.table[res.table["metric"] == metric].set_index("slice")
            d = compare(res, base)
            d = d[d["metric"] == metric].set_index("slice")
            for g in t.index:
                n_users = int(t.loc[g, "n_users"])
                f = in_group(found, sl, g)
                hit = sum(map(bool, f))
                rows.append({
                    "list_size": n, "knn_share": share, "item_group": g, "user_group": "choose",
                    "n_users": n_users, "unstable": n_users < UNSTABLE_BELOW,
                    "recall": t.loc[g, "mean"], "recall_lo": t.loc[g, "ci_lo"],
                    "recall_hi": t.loc[g, "ci_hi"], "diff": d.loc[g, "mean_diff"],
                    "diff_lo": d.loc[g, "ci_lo"], "diff_hi": d.loc[g, "ci_hi"],
                    "users_with_hit": hit,
                    "share_with_hit": hit / n_users if n_users else float("nan"),
                    "correct_found": sum(map(len, f)),
                    "correct_not_in_two_tower": sum(map(len, in_group(new, sl, g)))})
    return pd.DataFrame(rows)


def pick_share(table: pd.DataFrame, list_size: int, min_ratio: float) -> tuple[float, list[str]]:
    """The decision rule for one list size. Returns (share, one line of reasoning per mix).

    A mix passes if the paired 95% CI of its cold recall difference is above 0 AND its all-item
    recall is at least min_ratio of Two-Tower alone. Among the passing mixes the highest all-item
    recall wins (a tie goes to the smaller share). If none passes: 0.0, Two-Tower alone.
    """
    t = table[table["list_size"] == list_size].set_index(["knn_share", "item_group"])
    base = t.loc[(0.0, "all"), "recall"]
    best, best_recall, why = 0.0, -np.inf, []
    for share in sorted(s for s in t.index.unique("knn_share") if s > 0):
        cold, recall = t.loc[(share, "cold")], t.loc[(share, "all"), "recall"]
        cold_ok, all_ok = bool(cold["diff_lo"] > 0), bool(recall >= min_ratio * base)
        ratio = f"{recall / base:.1%}" if base > 0 else "n/a"
        why.append(f"{share:.0%} ContentKNN: {'PASS' if cold_ok and all_ok else 'FAIL'}. "
                   f"Cold difference {cold['diff']:+.4f} [{cold['diff_lo']:+.4f}, "
                   f"{cold['diff_hi']:+.4f}] ({'above 0' if cold_ok else 'not clearly above 0'}); "
                   f"all-item recall is {ratio} of Two-Tower alone "
                   f"({'enough' if all_ok else 'too low'}, needs {min_ratio:.0%}).")
        if cold_ok and all_ok and recall > best_recall:
            best, best_recall = float(share), recall
    return best, why


# ---------------------------------------------------------------------- printing
def print_table(table: pd.DataFrame) -> None:
    for n, part in table.groupby("list_size"):
        print(f"\n=== List of {n} products (choose group) ===")
        show = pd.DataFrame({
            "ContentKNN": part["knn_share"].map("{:.0%}".format), "items": part["item_group"],
            "users": part["n_users"].map("{:,}".format),
            f"Recall@{n} [95% CI]": [f"{r.recall:.4f} [{r.recall_lo:.4f}, {r.recall_hi:.4f}]"
                                     for r in part.itertuples()],
            "difference [95% CI]": [f"{r.diff:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}]"
                                    for r in part.itertuples()],
            "users with a hit": [f"{r.users_with_hit:,} ({r.share_with_hit:.1%})"
                                 for r in part.itertuples()],
            "correct found": part["correct_found"].map("{:,}".format),
            "not in Two-Tower": part["correct_not_in_two_tower"].map("{:,}".format)})
        print(show.to_string(index=False))
        weak = part.loc[part["unstable"], "item_group"].unique()
        if len(weak):
            print(f"UNSTABLE (fewer than {UNSTABLE_BELOW:,} users): {', '.join(weak)}")
    print("\nThe difference is against Two-Tower alone (0%) at the same list size.")


def print_knn_extra(tt, knn, prep, cfg) -> None:
    print("\nCorrect items that ContentKNN alone finds and the Two-Tower misses (choose group):")
    for n in cfg["v2"]["list_sizes"]:
        a, b = (found_items(r[:, :n], prep["targets"]) for r in (knn, tt))
        extra = [x - y for x, y in zip(a, b)]
        cold = in_group(extra, prep["slice_of_item"], "cold")
        print(f"  top {n}: {sum(map(len, extra)):,} of the {sum(map(len, a)):,} it finds "
              f"({sum(map(len, cold)):,} of them cold)")


def print_summary(table: pd.DataFrame, picks: dict) -> None:
    print("\n=== Summary in plain words (choose group) ===")
    t = table[table["item_group"].isin(["all", "cold"])].set_index(
        ["list_size", "knn_share", "item_group"])
    for n, share in picks.items():
        base, pick = t.loc[(n, 0.0, "all")], t.loc[(n, share, "all")]
        print(f"- List of {n}: the Two-Tower alone has a correct product for "
              f"{base['users_with_hit']:,} of {base['n_users']:,} people "
              f"({base['share_with_hit']:.1%}).")
        if share == 0:
            print("  No mix passed the rule, so the pick is the Two-Tower alone.")
        else:
            c0, c1 = t.loc[(n, 0.0, "cold")], t.loc[(n, share, "cold")]
            print(f"  Pick: {share:.0%} from ContentKNN. That gives {pick['users_with_hit']:,} "
                  f"people ({pick['share_with_hit']:.1%}), and {c1['correct_found']:,} correct "
                  f"brand-new products instead of {c0['correct_found']:,}.")
    print("- Finding more correct products does NOT yet prove that the final top 10 is better: the "
          "ranker still has to put them at the top. Step 1b tests that.")


# ---------------------------------------------------------------------- main
def run(interim: str, artifacts: str, reports: str | None = None, cfg: dict | None = None,
        final_path=tw.FINAL_YAML, v2_path=V2_YAML, tuning_csv="auto",
        expect_users: int | None = EXPECTED_USERS, expect_hits: dict | None = EXPECTED_HITS,
        expect_knn: dict | None = EXPECTED_KNN) -> dict:
    """tuning_csv and expect_*: None skips that safety check (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    v2, art = cfg["v2"], Path(artifacts)
    if 0 not in v2["knn_shares"]:
        raise ValueError("v2.knn_shares must contain 0.0 (Two-Tower alone, the reference)")
    n_max = max(v2["list_sizes"])

    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    inter = inter[inter["ts"] < cutoffs["T2"]]           # no test event stays in memory
    prep = rp.prepare_window(inter, items, item_index, cutoffs, WINDOW, cfg)
    users = prep["user_ids"]
    if expect_users is not None:
        check_values("number of validation users", {"users": expect_users},
                     {"users": len(users)}, 0)
    common = {"cutoffs": cutoffs, "item_index": item_index, "seed": cfg["seed"],
              "features_dir": feats}

    print(f"\n--- Two-Tower: top {n_max} for {len(users):,} validation users ---")
    model, ckpt = load_two_tower(inter, items, common, cfg, art)
    tt = model.recommend(users, n_max, prep["seen"])
    del model
    tw.free_memory()                                     # the GPU is not needed any more
    csv = tw.find_tuning_csv(art) if tuning_csv == "auto" else tuning_csv
    check_two_tower(tt, prep, cfg, csv, expect_hits)

    print(f"\n--- ContentKNN: top {n_max} for the same users (CPU) ---")
    knn_model = ContentKNN().fit(inter, items, window=CUT, **common)
    check_knn(knn_model, prep, cfg, expect_knn)
    knn = knn_model.recommend(users, n_max, prep["seen"])
    del knn_model

    # From here on: the choose group only.
    choose, check = choose_and_check_groups(users, v2["choose_frac"], cfg["seed"])
    print(f"\nValidation users: {choose.sum():,} in the choose group (used below), "
          f"{check.sum():,} in the check group (not looked at).")
    small, tt = select_users(prep, tt, choose)
    _, knn = select_users(prep, knn, choose)

    table = score_mixes(tt, knn, small, cfg)
    print_table(table)
    print_knn_extra(tt, knn, small, cfg)

    print("\n=== Decision rule ===")
    picks, reasons = {}, {}
    for n in v2["list_sizes"]:
        if n <= cfg["ranker"]["n_candidates"]:           # version 1's size: for learning only
            continue
        picks[n], reasons[n] = pick_share(table, n, v2["min_all_recall_ratio"])
        print(f"List of {n}: pick {picks[n]:.0%} ContentKNN.")
        for line in reasons[n]:
            print(f"  {line}")

    out_csv = Path(reports or v2["reports_dir"]) / "candidate_mix.csv"
    out_json = art / v2["artifacts_subdir"] / "candidate_mix_choice.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    choice = {"knn_share": {str(n): s for n, s in picks.items()},
              "why": {str(n): r for n, r in reasons.items()},
              "window": WINDOW, "user_group": "choose", "n_users": int(choose.sum()),
              "settings": v2, "seed": cfg["seed"],
              "two_tower_checkpoint": ckpt.relative_to(art).as_posix(),
              "git_commit": current_commit()}
    out_json.write_text(json.dumps(choice, indent=2))
    print(f"\nSaved {out_csv}\nSaved {out_json}")
    print_summary(table, picks)
    return {"table": table, "choice": choice}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Longer and mixed shortlists (validation only).")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    run(a.interim, a.artifacts, a.reports)
