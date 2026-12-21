"""Day 1 EDA helpers: counts, cutoffs preview, cold / long-tail / warm counts, definition checks.

Plain words:
- positive      = an interaction with label == 1 (rating >= 4, verified if configured).
- cutoff C      = the moment we "freeze" what the model knows. Only events with ts < C are history.
- target        = a positive that happens AFTER the cutoff (inside the evaluation window); the
                  model must find it.
- cold          = the item's GLOBAL first review time (items.first_ts) is >= C: nobody had
                  reviewed it yet when we froze the history.
- long-tail     = 1..5 positives before C.   warm = more than 5 positives before C.
- no_positive_history = reviewed before C (first_ts < C) but zero POSITIVE reviews before C.
Cold is never inferred from the windowed or subsampled interactions, only from items.first_ts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

SLICES = ["cold", "longtail", "warm", "no_positive_history"]


# --------------------------------------------------------------------------- loading
def load_full_outputs(interim_dir: str | Path = "data/interim"):
    """Read ONLY the full-run files. Fails clearly if only sample outputs exist."""
    d = Path(interim_dir)
    inter_p, items_p = d / "interactions.parquet", d / "items.parquet"
    if not (inter_p.exists() and items_p.exists()):
        found_sample = (d / "sample" / "interactions.parquet").exists()
        raise FileNotFoundError(
            f"Full-run outputs not found in {d}/ (need interactions.parquet and items.parquet). "
            + ("Only data/interim/sample/ exists here, and this notebook must not use it. "
               if found_sample else "")
            + "Run the full ETL (python -m novarec.data.etl) on Colab, or make sure Google "
              "Drive is mounted so data/ points to your Drive copy."
        )
    return pd.read_parquet(inter_p), pd.read_parquet(items_p)


def to_date(seconds) -> str:
    return pd.Timestamp(int(seconds), unit="s").strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------- overview
def overview(inter: pd.DataFrame, items: pd.DataFrame) -> dict:
    """Headline counts. Sparsity = share of the user x item grid with NO positive."""
    users = inter["user_id"].nunique()
    n_items = len(items)
    pos = int((inter["label"] == 1).sum())
    return {
        "rows": len(inter), "users": users, "items": n_items, "positives": pos,
        "items_with_meta": int(items["has_meta"].sum()),
        "sparsity": 1.0 - pos / (users * n_items) if users and n_items else float("nan"),
    }


def plot_degree_histograms(inter: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Interactions per user and per item, log-scaled (long tails are the whole story)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for col, name in (("user_id", "per_user"), ("item_id", "per_item")):
        counts = inter.groupby(col).size()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(counts, bins=np.logspace(0, np.log10(max(counts.max(), 2)), 50))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"interactions {name.replace('_', ' ')}")
        ax.set_ylabel(f"number of {col.split('_')[0]}s")
        fig.tight_layout()
        p = out_dir / f"interactions_{name}_hist.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- dates
def date_range(inter: pd.DataFrame) -> tuple[str, str]:
    return to_date(inter["ts"].min()), to_date(inter["ts"].max())


def monthly_volume(inter: pd.DataFrame) -> pd.Series:
    month = pd.to_datetime(inter["ts"], unit="s").dt.to_period("M")
    return inter.groupby(month).size()


def plot_monthly_volume(inter: pd.DataFrame, out_dir: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = monthly_volume(inter)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(vol.index.to_timestamp(), vol.values)
    ax.set_ylabel("interactions per month")
    ax.set_xlabel("month")
    fig.tight_layout()
    p = out_dir / "monthly_volume.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- cutoffs
def compute_cutoffs(inter: pd.DataFrame, split_cfg: dict) -> dict:
    """Cutoffs from the CALENDAR span of the kept window (not event counts), unix seconds.

    start = midnight (UTC) of the first day in the data; end = latest timestamp.
    T2 = end - test_frac*span ; T1 = T2 - val_frac*span ; T0 = T1 - ranker_frac*(T1 - start).
    """
    start = int(pd.Timestamp(int(inter["ts"].min()), unit="s").normalize().timestamp())
    end = int(inter["ts"].max())
    span = end - start
    t2 = end - split_cfg["test_frac_time"] * span
    t1 = t2 - split_cfg["val_frac_time"] * span
    t0 = t1 - split_cfg["ranker_frac_time"] * (t1 - start)
    return {"window_start": start, "T0": t0, "T1": t1, "T2": t2, "window_end": end}


def save_cutoffs_preview(cutoffs: dict, path: str | Path = "artifacts/cutoffs_preview.json"):
    """Preview only. Never writes artifacts/cutoffs.json (that is the real split's job)."""
    path = Path(path)
    if path.name == "cutoffs.json":
        raise ValueError("refusing to overwrite cutoffs.json; this is a preview")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in cutoffs.items()}
    out.update({f"{k}_date": to_date(v) for k, v in cutoffs.items()})
    path.write_text(json.dumps(out, indent=2))
    return path


def windows(cutoffs: dict) -> dict:
    """The four evaluation windows: name -> (C, lo, hi). Targets are positives with lo <= ts < hi."""
    t0, t1, t2 = cutoffs["T0"], cutoffs["T1"], cutoffs["T2"]
    return {
        "validation": (t1, t1, t2),
        "test": (t2, t2, float("inf")),
        "ranker_A": (t0, t0, t1),
        "ranker_B": (t1, t1, t2),
    }


# --------------------------------------------------------------------------- slices
def classify_items(inter: pd.DataFrame, items: pd.DataFrame, C: float, longtail_max: int = 5):
    """Return (slice per item_id, positive count before C per item_id)."""
    pos_before = (inter.loc[(inter["label"] == 1) & (inter["ts"] < C), "item_id"]
                  .value_counts())
    it = items.set_index("item_id")
    n = pos_before.reindex(it.index).fillna(0).astype(int)
    sl = pd.Series("warm", index=it.index, dtype=object)
    sl[n <= longtail_max] = "longtail"
    sl[n == 0] = "no_positive_history"
    sl[it["first_ts"] >= C] = "cold"          # global first review: decided from items only
    return sl, n


def window_targets(inter, items, C, lo, hi, longtail_max: int = 5):
    """Valid targets in [lo, hi) for cutoff C, with their slice, plus drop counts."""
    sl, _ = classify_items(inter, items, C, longtail_max)
    has_meta = items.set_index("item_id")["has_meta"]
    tg = inter[(inter["label"] == 1) & (inter["ts"] >= lo) & (inter["ts"] < hi)]
    n_all = len(tg)
    tg = tg[tg["item_id"].map(has_meta).fillna(False).astype(bool)]
    dropped_meta = n_all - len(tg)
    users_before = tg["user_id"].nunique()
    prior = inter.loc[(inter["label"] == 1) & (inter["ts"] < C), "user_id"].unique()
    tg = tg[tg["user_id"].isin(prior)]
    stats = {"targets_dropped_no_meta": dropped_meta,
             "users_dropped_no_prior_positive": users_before - tg["user_id"].nunique()}
    tg = tg.assign(slice=tg["item_id"].map(sl))
    return tg, stats


def window_table(inter, items, cutoffs: dict, split_cfg: dict) -> pd.DataFrame:
    lt = split_cfg["longtail_max_train_interactions"]
    rows = []
    for name, (C, lo, hi) in windows(cutoffs).items():
        tg, st = window_targets(inter, items, C, lo, hi, lt)
        row = {"window": name, "C": to_date(C), "valid_targets": len(tg),
               "targets_dropped_no_meta": st["targets_dropped_no_meta"],
               "users_dropped_no_prior_positive": st["users_dropped_no_prior_positive"],
               "users_with_any_target": tg["user_id"].nunique()}
        for s in SLICES:
            row[f"users_{s}"] = tg.loc[tg["slice"] == s, "user_id"].nunique()
        rows.append(row)
    return pd.DataFrame(rows).set_index("window")


def cold_user_sweep(inter, items, split_cfg: dict,
                    fracs=(0.05, 0.10, 0.15, 0.20, 0.25)) -> pd.DataFrame:
    """Cold-target users in the TEST window for several test_frac_time values."""
    rows = []
    for f in fracs:
        cfg = {**split_cfg, "test_frac_time": f}
        cut = compute_cutoffs(inter, cfg)
        C, lo, hi = windows(cut)["test"]
        tg, _ = window_targets(inter, items, C, lo, hi, split_cfg["longtail_max_train_interactions"])
        rows.append({"test_frac_time": f, "T2": to_date(C),
                     "valid_targets": len(tg),
                     "users_with_cold_target": tg.loc[tg["slice"] == "cold", "user_id"].nunique()})
    return pd.DataFrame(rows).set_index("test_frac_time")


def needs_wider_window(n_cold_users: int, threshold: int = 1000) -> bool:
    return n_cold_users < threshold


# --------------------------------------------------------------------------- checks
def check_cold_have_no_history(inter, items, C) -> tuple[str, bool, str]:
    """Every cold item must have zero interactions before C (else first_ts is wrong)."""
    cold = items.loc[items["first_ts"] >= C, "item_id"]
    bad = inter[inter["item_id"].isin(cold) & (inter["ts"] < C)]["item_id"].nunique()
    return (f"cold items have no interactions before {to_date(C)}", bad == 0,
            f"{len(cold):,} cold items, {bad} with earlier interactions")


def check_first_ts_order(items) -> tuple[str, bool, str]:
    """first_ts is the global earliest, so first_ts_window can never be earlier."""
    bad = int((items["first_ts_window"] < items["first_ts"]).sum())
    return ("no item has first_ts_window < first_ts", bad == 0, f"{bad} violations")


def spot_check_sample(inter, items, C, n: int = 10, seed: int = 42,
                      longtail_max: int = 5) -> pd.DataFrame:
    """n random cold + n random warm items, dates readable, with positives before C."""
    sl, cnt = classify_items(inter, items, C, longtail_max)
    parts = []
    for s in ("cold", "warm"):
        ids = sl.index[sl == s]
        pick = pd.Series(ids).sample(min(n, len(ids)), random_state=seed) if len(ids) else []
        parts.append(items.set_index("item_id").loc[list(pick)].assign(slice=s))
    out = pd.concat(parts).reset_index()
    out["positives_before_C"] = out["item_id"].map(cnt)
    out["first_ts_date"] = out["first_ts"].map(to_date)
    out["first_ts_window_date"] = out["first_ts_window"].map(to_date)
    out.insert(0, "cutoff", to_date(C))
    return out[["cutoff", "slice", "item_id", "title", "first_ts", "first_ts_date",
                "first_ts_window_date", "positives_before_C"]]


def earliest_raw_timestamps(jsonl_path: str | Path, item_ids, divisor: int = 1000) -> dict:
    """One streaming pass over the RAW reviews: earliest timestamp (seconds) per wanted item."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The full raw file (~9 GB) is only on Colab/Drive, so this "
            "independent check can only run there.")
    want = set(item_ids)
    best: dict = {}
    with open(path, "rb") as f:
        for line in f:
            try:
                r = orjson.loads(line)
                item = r.get("parent_asin")
                if item not in want:
                    continue
                ts = int(r["timestamp"]) // divisor
            except (orjson.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
                continue
            if item not in best or ts < best[item]:
                best[item] = ts
    return best


def compare_with_first_ts(raw_min: dict, items: pd.DataFrame, item_ids) -> pd.DataFrame:
    ft = items.set_index("item_id")["first_ts"]
    rows = []
    for i in item_ids:
        raw = raw_min.get(i)
        rows.append({"item_id": i, "first_ts": int(ft[i]), "raw_earliest": raw,
                     "result": "PASS" if raw is not None and raw == int(ft[i]) else "FAIL"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- findings
def findings_markdown(ov: dict, dates: tuple, cutoffs: dict, table: pd.DataFrame,
                      checks: list, sweep: pd.DataFrame | None, no_hist_items: dict) -> str:
    n_cold_test = int(table.loc["test", "users_cold"])
    lines = [
        "## Day 1c: EDA (full run)",
        (f"- Data: {ov['users']:,} users, {ov['items']:,} items, {ov['positives']:,} positives, "
         f"sparsity {ov['sparsity']:.6f}; dates {dates[0]} .. {dates[1]}. "
         "No users were subsampled, so counts cover ALL users with >= 3 positives in the window."),
        (f"- Cutoffs (preview): T0 {to_date(cutoffs['T0'])}, T1 {to_date(cutoffs['T1'])}, "
         f"T2 {to_date(cutoffs['T2'])}."),
        f"- Test users with >= 1 cold target: {n_cold_test:,} "
        + ("(BELOW ~1,000: numbers would be unstable; see the test_frac_time table)."
           if needs_wider_window(n_cold_test) else "(enough for stable numbers)."),
        "- Items with first_ts < cutoff but zero positives before it (no-positive-history): "
        + ", ".join(f"{k}: {v:,}" for k, v in no_hist_items.items()) + ".",
        "- Definition checks: " + "; ".join(
            f"{'PASS' if ok else 'FAIL'} {name}" for name, ok, _ in checks) + ".",
        "",
        "```",
        table.to_string(),
        "```",
    ]
    if sweep is not None:
        lines += ["", "Cold-user count by test window size:", "```", sweep.to_string(), "```"]
    return "\n".join(lines) + "\n"


def append_notes(text: str, path: str | Path = "reports/notes.md") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n" + text)
