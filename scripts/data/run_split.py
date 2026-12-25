"""Build the split windows, write artifacts/cutoffs.json and print the report (Colab CPU).

Usage:  python scripts/data/run_split.py [--interim data/interim] [--artifacts artifacts]
Reads ONLY the full outputs (fails clearly if only data/interim/sample/ exists).
"""
from __future__ import annotations

import argparse

import pandas as pd

from novarec.config import load_config
from novarec.data import eda, split

SLICES = eda.SLICES


def run(interim: str, artifacts: str, notes: str = "reports/notes.md") -> bool:
    cfg = load_config()
    sc = cfg["split"]
    lt = sc["longtail_max_train_interactions"]
    inter, items = eda.load_full_outputs(interim)

    cut = split.compute_cutoffs(inter, cfg)
    path = split.save_cutoffs(cut, cfg, f"{artifacts}/cutoffs.json")
    print(f"Wrote {path}")
    for k in ("window_start", "T0", "T1", "T2", "window_end"):
        print(f"  {k}: {eda.to_date(cut[k])}")

    w = split.make_windows(inter, cut)
    print("\nWindow sizes (rows):")
    for name, df in w.items():
        print(f"  {name:20s} {len(df):>12,}  users {df['user_id'].nunique():>10,}")

    rows = []
    for name, (C, lo, hi) in split.eval_windows(cut).items():
        # targets come from the window frames made by make_windows (independent of eda)
        frame = {"validation": "val", "test": "test",
                 "ranker_A": "ranker_val_labels", "ranker_B": "ranker_test_labels"}[name]
        tg, _ = split.eval_targets(inter, items, C, lo, hi, lt)
        assert len(tg) <= int((w[frame]["label"] == 1).sum())
        row = {"window": name, "targets": len(tg), "users": tg["user_id"].nunique()}
        for s in SLICES:
            row[f"targets_{s}"] = int((tg["slice"] == s).sum())
            row[f"users_{s}"] = tg.loc[tg["slice"] == s, "user_id"].nunique()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("window")
    print("\nTargets and users per window and slice:")
    print(table.T.to_string())

    print("\nUsers with >= 1 cold target:")
    unstable = []
    for name in table.index:
        n = int(table.loc[name, "users_cold"])
        flag = "  UNSTABLE (< ~1,000: numbers will be noisy)" if eda.needs_wider_window(n) else ""
        if flag:
            unstable.append(name)
        print(f"  {name:12s} {n:>8,}{flag}")

    # Consistency: same fractions -> same counts as eda's preview table.
    ref = eda.window_table(inter, items, eda.compute_cutoffs(inter, sc), sc)
    ok = True
    for name in table.index:
        if (table.loc[name, "targets"] != ref.loc[name, "valid_targets"]
                or table.loc[name, "users"] != ref.loc[name, "users_with_any_target"]
                or any(table.loc[name, f"users_{s}"] != ref.loc[name, f"users_{s}"]
                       for s in SLICES)):
            ok = False
    print(f"\nConsistency check vs eda preview "
          f"({sc['test_frac_time']}/{sc['val_frac_time']}/{sc['ranker_frac_time']}): "
          f"{'PASS' if ok else 'FAIL'}")

    cold_t, cold_v = int(table.loc["test", "users_cold"]), int(table.loc["validation", "users_cold"])
    eda.append_notes(
        "## Day 2: split (full run)\n"
        f"- Cutoffs T0 {eda.to_date(cut['T0'])}, T1 {eda.to_date(cut['T1'])}, "
        f"T2 {eda.to_date(cut['T2'])}; written to artifacts/cutoffs.json.\n"
        f"- Rows: train {len(w['train']):,}, val {len(w['val']):,}, test {len(w['test']):,}.\n"
        f"- Users with a cold target: validation {cold_v:,}, test {cold_t:,}"
        + (f" (UNSTABLE in: {', '.join(unstable)})" if unstable else " (enough)") + ".\n"
        f"- Consistency with eda preview: {'PASS' if ok else 'FAIL'}.", notes)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--notes", default="reports/notes.md")
    a = ap.parse_args()
    raise SystemExit(0 if run(a.interim, a.artifacts, a.notes) else 1)
