"""Day 1. Stream the raw JSONL files -> clean Parquet files.

Outputs (data/interim/, or data/interim/sample/ for sample runs):
  item_global_first_ts.parquet : item_id, first_ts   (earliest review of each item, ALL data)
  interactions.parquet : user_id, item_id(=parent_asin), ts (unix seconds), rating, verified, label
  items.parquet        : item_id, title, features, description, categories, main_category,
                         has_meta, first_ts (global), first_ts_window (earliest kept interaction)
Rules: see docs/04_data_and_split_spec.md. No leakage-prone columns (average_rating, rating_number).

How it stays small in memory (plain words):
  1. One pass over the reviews file. For every item we remember its earliest review time
     (this is the item's true "birth date"; it later decides which items are cold).
     Every valid row is also written to one of N small Parquet "buckets", chosen by a stable
     hash of user_id. All reviews of one user land in the same bucket.
  2. Each bucket is cleaned on its own (window, dedupe, label, user filter), because all of
     those steps only look at one user at a time. Only one bucket is in RAM at once.
  3. If too many rows remain, whole USERS are sampled (never single events).
  4. Metadata is streamed last, keeping only the items that are still in the data.

Run:  python -m novarec.data.etl                                   (full files)
      python -m novarec.data.etl --config configs/dev_small.yaml --sample-lines   (sample)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from tqdm import tqdm

from novarec.config import ROOT, load_config

INTERACTION_COLS = ["user_id", "item_id", "ts", "rating", "verified", "label"]
ITEM_COLS = ["item_id", "title", "features", "description", "categories", "main_category",
             "has_meta", "first_ts", "first_ts_window"]
# Plausible review times (seconds): 1990-01-01 .. 2100-01-01. Anything else is a bad value.
MIN_PLAUSIBLE_S = 631_152_000
MAX_PLAUSIBLE_S = 4_102_444_800
DEFAULT_NOTES = object()  # sentinel: "use reports/notes.md"


# --------------------------------------------------------------------------- small helpers
def _date(seconds) -> str:
    return pd.Timestamp(int(seconds), unit="s").strftime("%Y-%m-%d %H:%M")


def _iter_lines(path: Path, limit: int | None = None):
    """Yield raw lines (bytes) one at a time. Never loads the file."""
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                return
            yield line


def detect_timestamp_unit(path: Path, n: int = 1000) -> tuple[str, dict]:
    """Look at the first n timestamps. 13 digits = milliseconds, 10 digits = seconds."""
    digits = Counter()
    values = []
    for line in _iter_lines(path, limit=n):
        try:
            ts = orjson.loads(line).get("timestamp")
            ts = int(ts)
        except (orjson.JSONDecodeError, TypeError, ValueError, AttributeError):
            continue
        digits[len(str(abs(ts)))] += 1
        values.append(ts)
    if not values:
        raise ValueError(f"Could not read any timestamp from the first {n} lines of {path}")
    median = float(np.median(values))
    if 1e11 <= median < 1e14:
        unit = "ms"
    elif 1e8 <= median < 1e11:
        unit = "s"
    else:
        raise ValueError(f"Cannot tell the timestamp unit (median={median}, digits={dict(digits)})")
    return unit, dict(sorted(digits.items()))


def parse_review_line(line: bytes, divisor: int, stats: Counter):
    """Return (user, item, ts_seconds, rating, verified) or None. Counts every problem."""
    try:
        r = orjson.loads(line)
        if not isinstance(r, dict):
            raise TypeError
    except (orjson.JSONDecodeError, TypeError):
        stats["malformed_lines"] += 1
        return None
    raw_ts = r.get("timestamp")
    try:
        ts = int(raw_ts) // divisor
    except (TypeError, ValueError):
        stats["missing_timestamp"] += 1
        return None
    if not MIN_PLAUSIBLE_S <= ts <= MAX_PLAUSIBLE_S:
        stats["implausible_timestamp"] += 1
        return None
    item = r.get("parent_asin")
    if not item or not isinstance(item, str):
        stats["missing_item_id"] += 1
        return None
    user = r.get("user_id")
    rating = r.get("rating")
    try:
        rating = float(rating)
    except (TypeError, ValueError):
        rating = float("nan")
    ver = r.get("verified_purchase")
    if not isinstance(ver, bool):
        stats["missing_verified"] += 1
        ver = False
    return (user if user and isinstance(user, str) else None, item, ts, rating, ver)


# --------------------------------------------------------------------------- step 0 + 1
def stream_reviews(path: Path, divisor: int, work_dir: Path, n_buckets: int,
                   chunk_rows: int, limit: int | None = None):
    """One pass over the reviews file.

    Returns (stats, first_ts dict, min_ts, max_ts). Writes valid rows to bucket folders.
    first_ts uses EVERY row with a valid item and time (even if user_id is missing), before
    any window or user filter, so it is the item's true first review time.
    """
    stats: Counter = Counter()
    first_ts: dict[str, int] = {}
    min_ts, max_ts = None, None
    cols = {"user_id": [], "item_id": [], "ts": [], "rating": [], "verified": []}
    chunk_no = 0

    def flush():
        nonlocal chunk_no
        if not cols["ts"]:
            return
        df = pd.DataFrame(cols).astype({"ts": "int64", "rating": "float32", "verified": "bool"})
        bucket = pd.util.hash_array(df["user_id"].to_numpy(dtype=object)) % np.uint64(n_buckets)
        for b, part in df.groupby(bucket, sort=True):
            d = work_dir / "buckets" / f"b{int(b):03d}"
            d.mkdir(parents=True, exist_ok=True)
            part.to_parquet(d / f"part_{chunk_no:05d}.parquet", index=False)
        chunk_no += 1
        for v in cols.values():
            v.clear()

    for line in tqdm(_iter_lines(path, limit), desc="reviews", unit=" lines", mininterval=5):
        stats["lines_read"] += 1
        row = parse_review_line(line, divisor, stats)
        if row is None:
            continue
        user, item, ts, rating, ver = row
        if item not in first_ts or ts < first_ts[item]:
            first_ts[item] = ts
        min_ts = ts if min_ts is None else min(min_ts, ts)
        max_ts = ts if max_ts is None else max(max_ts, ts)
        if user is None:
            stats["missing_user_id"] += 1
            continue
        if np.isnan(rating):
            stats["missing_rating"] += 1
        stats["valid_rows"] += 1
        cols["user_id"].append(user)
        cols["item_id"].append(item)
        cols["ts"].append(ts)
        cols["rating"].append(rating)
        cols["verified"].append(ver)
        if len(cols["ts"]) >= chunk_rows:
            flush()
    flush()
    return stats, first_ts, min_ts, max_ts


# --------------------------------------------------------------------------- step 2 + 3a
def window_cutoff(max_ts: int, window_years: int) -> int:
    """Start of the kept window: `window_years` back from the LATEST timestamp in the data."""
    return int((pd.Timestamp(int(max_ts), unit="s") - pd.DateOffset(years=window_years)).timestamp())


def clean_and_filter(df: pd.DataFrame, cfg: dict, cutoff: int):
    """Window -> dedupe -> label -> user filter, for rows that are in FILE ORDER.

    Works on any set of complete users (a bucket, or the whole toy file in tests).
    Returns (kept rows, stats Counter).
    """
    d = cfg["data"]
    s: Counter = Counter()
    s["rows_in"] = len(df)

    df = df[df["ts"] >= cutoff]
    s["rows_after_window"] = len(df)

    # First event per (user, item): stable sort keeps file order for equal timestamps.
    df = df.sort_values("ts", kind="stable")
    df = df.drop_duplicates(["user_id", "item_id"], keep="first")
    s["rows_after_dedupe"] = len(df)

    # Label. positive_any = rating rule only; label also applies the verified rule if asked.
    positive_any = df["rating"] >= d["positive_min_rating"]
    label = positive_any & df["verified"] if d["prefer_verified"] else positive_any
    df = df.assign(label=label.astype("int8"))
    s["positives_rating_only"] = int(positive_any.sum())
    s["positives_with_verified"] = int((positive_any & df["verified"]).sum())
    s["positives_final"] = int(df["label"].sum())
    s["positives_lost_to_verified_rule"] = int(positive_any.sum() - df["label"].sum())

    # Users with enough positives (counted here, over the whole window).
    pos = df.groupby("user_id")["label"].sum()
    keep_users = pos.index[pos >= d["min_user_positives"]]
    s["users_before_filter"] = len(pos)
    s["users_after_filter"] = len(keep_users)
    df = df[df["user_id"].isin(keep_users)]
    s["rows_after_user_filter"] = len(df)
    return df.reset_index(drop=True), s


def subsample_users(user_counts: pd.Series, max_rows: int, seed: int) -> pd.Index:
    """Pick whole users, in a seeded random order, until max_rows would be exceeded.

    user_counts: index = user_id, value = number of events. The result depends only on the
    set of users and the seed (not on how users were bucketed).
    """
    if int(user_counts.sum()) <= max_rows:
        return user_counts.index
    users = user_counts.sort_index()
    order = np.random.default_rng(seed).permutation(len(users))
    shuffled = users.iloc[order]
    keep = shuffled.cumsum() <= max_rows
    return shuffled.index[keep.to_numpy()]


def _read_bucket(d: Path) -> pd.DataFrame:
    parts = sorted(d.glob("part_*.parquet"))  # chunk order = file order
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


# --------------------------------------------------------------------------- step 4
def _join_text(x) -> str:
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, list):
        return " ".join(str(s).strip() for s in x if s).strip()
    return ""


def stream_meta(path: Path, item_ids: set, limit: int | None = None):
    """Stream the metadata file, keeping ONLY the allowed fields of items in item_ids."""
    rows, seen = [], set()
    stats: Counter = Counter()
    for line in tqdm(_iter_lines(path, limit), desc="meta", unit=" lines", mininterval=5):
        stats["meta_lines_read"] += 1
        try:
            r = orjson.loads(line)
            item = r.get("parent_asin")
        except (orjson.JSONDecodeError, AttributeError):
            stats["meta_malformed_lines"] += 1
            continue
        if item not in item_ids:
            continue
        if item in seen:
            stats["meta_duplicate_ids"] += 1
            continue
        seen.add(item)
        cats = r.get("categories")
        rows.append({
            "item_id": item,
            "title": _join_text(r.get("title")),
            "features": _join_text(r.get("features")),
            "description": _join_text(r.get("description")),
            "categories": [str(c) for c in cats] if isinstance(cats, list) else [],
            "main_category": _join_text(r.get("main_category")),
        })
    cols = ["item_id", "title", "features", "description", "categories", "main_category"]
    return pd.DataFrame(rows, columns=cols), stats


def build_items(inter: pd.DataFrame, meta: pd.DataFrame, global_first: pd.Series) -> pd.DataFrame:
    """One row per item in the final interactions; items without metadata get has_meta=False."""
    items = pd.DataFrame({"item_id": inter["item_id"].unique()})
    items = items.merge(meta, on="item_id", how="left")
    items["has_meta"] = items["title"].notna()
    for c in ["title", "features", "description", "main_category"]:
        items[c] = items[c].fillna("")
    items["categories"] = items["categories"].apply(lambda v: v if isinstance(v, list) else [])
    items["first_ts"] = items["item_id"].map(global_first).astype("int64")
    window_first = inter.groupby("item_id")["ts"].min()
    items["first_ts_window"] = items["item_id"].map(window_first).astype("int64")
    return items[ITEM_COLS]


# --------------------------------------------------------------------------- driver
def run(cfg: dict, sample_lines: int | None = None, resume: bool = False,
        keep_work: bool = False, raw_dir: Path | None = None, out_dir: Path | None = None,
        notes_path=DEFAULT_NOTES) -> dict:
    """Run the whole ETL. Returns the summary numbers (also printed and saved to notes)."""
    d = cfg["data"]
    raw_dir = Path(raw_dir) if raw_dir else ROOT / cfg["paths"]["raw"]
    interim = ROOT / cfg["paths"]["interim"]
    sample = sample_lines is not None
    out_dir = Path(out_dir) if out_dir else (interim / "sample" if sample else interim)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_etl_work"
    if notes_path is DEFAULT_NOTES:
        notes_path = ROOT / "reports" / "notes.md"

    def raw_name(key):
        name = Path(d[key]).name
        return name.replace(".jsonl", ".sample.jsonl") if sample else name

    reviews_path, meta_path = raw_dir / raw_name("reviews_file"), raw_dir / raw_name("meta_file")
    for p in (reviews_path, meta_path):
        if not p.exists():
            hint = "run novarec.data.download --sample-lines N" if sample else \
                "run novarec.data.download (full) or use --sample-lines for the sample files"
            raise FileNotFoundError(f"{p} not found; {hint}")

    n_buckets = int(d.get("n_buckets", 32))
    chunk_rows = int(d.get("chunk_rows", 1_000_000))
    odd: list[str] = []  # things that look off; reported, never silently fixed

    # ---- Step 0/1: unit, global first_ts, bucket files
    unit, digits = detect_timestamp_unit(reviews_path)
    print(f"[step 0] timestamp unit detected: {unit} (digit-length counts: {digits})")
    if unit != d.get("timestamp_unit"):
        odd.append(f"config says timestamp_unit={d.get('timestamp_unit')} but data looks like "
                   f"'{unit}'; used the detected unit")
    divisor = 1000 if unit == "ms" else 1
    marker = work / "pass1.done.json"
    first_path = out_dir / "item_global_first_ts.parquet"
    if resume and marker.exists() and first_path.exists():
        print("[resume] reusing finished pass over the reviews file")
        saved = json.loads(marker.read_text())
        stats = Counter(saved["stats"])
        min_ts, max_ts = saved["min_ts"], saved["max_ts"]
        global_first = pd.read_parquet(first_path).set_index("item_id")["first_ts"]
    else:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        t0 = time.time()
        stats, first_dict, min_ts, max_ts = stream_reviews(
            reviews_path, divisor, work, n_buckets, chunk_rows, limit=sample_lines)
        if max_ts is None:
            raise ValueError("No valid review rows were found.")
        global_first = pd.Series(first_dict, name="first_ts", dtype="int64")
        global_first.index.name = "item_id"
        global_first.reset_index().to_parquet(first_path, index=False)
        marker.write_text(json.dumps({"stats": dict(stats), "min_ts": min_ts, "max_ts": max_ts}))
        print(f"[step 0/1] pass over reviews took {time.time() - t0:.0f}s")
    if sample:
        print("WARNING: sample run. first_ts is only 'global' WITHIN THE SAMPLE. The real global "
              "first_ts exists only after the full run. Do not use sample outputs for the split.")
    print(f"[step 0] review dates in file: {_date(min_ts)} .. {_date(max_ts)} (before any filter)")
    if max_ts > time.time():
        odd.append(f"latest review time {_date(max_ts)} is in the future; the window is measured "
                   "from it, so check for bad timestamps")
    if stats["implausible_timestamp"]:
        odd.append(f"{stats['implausible_timestamp']} rows had timestamps outside 1990..2100 "
                   "and were dropped")

    cutoff = window_cutoff(max_ts, d["window_years"])
    print(f"[step 1] window: last {d['window_years']} years back from latest review -> "
          f"{_date(cutoff)} .. {_date(max_ts)}")

    # ---- Step 2/3a: per bucket
    agg: Counter = Counter()
    user_counts = []
    kept_dir = work / "kept"
    kept_dir.mkdir(exist_ok=True)
    for bdir in tqdm(sorted((work / "buckets").glob("b*")), desc="buckets"):
        kept, s = clean_and_filter(_read_bucket(bdir), cfg, cutoff)
        agg.update(s)
        if len(kept):
            kept.to_parquet(kept_dir / f"{bdir.name}.parquet", index=False)
            user_counts.append(kept.groupby("user_id").size())
    counts = pd.concat(user_counts) if user_counts else pd.Series(dtype="int64")

    # ---- Step 3b: user-level subsampling
    rows_before = int(counts.sum())
    keep_users = subsample_users(counts, d["max_interactions"], cfg["seed"])
    subsampled = len(keep_users) < len(counts)
    frames = []
    for p in sorted(kept_dir.glob("*.parquet")):
        df = pd.read_parquet(p)
        frames.append(df[df["user_id"].isin(keep_users)] if subsampled else df)
    inter = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        {c: pd.Series(dtype=t) for c, t in zip(
            INTERACTION_COLS, ["str", "str", "int64", "float32", "bool", "int8"])})
    inter = inter[INTERACTION_COLS]
    inter = inter.sort_values(["ts", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    inter.to_parquet(out_dir / "interactions.parquet", index=False)
    print(f"[step 3] subsample users: rows before {rows_before:,} -> after {len(inter):,} "
          f"(limit {d['max_interactions']:,}; users {len(counts):,} -> {len(keep_users):,})")

    # ---- Step 4: metadata
    item_set = set(inter["item_id"].unique())
    meta, mstats = stream_meta(meta_path, item_set, limit=sample_lines)
    items = build_items(inter, meta, global_first)
    items.to_parquet(out_dir / "items.parquet", index=False)

    # ---- Summary
    n_users, n_items, n_rows = inter["user_id"].nunique(), len(items), len(inter)
    n_pos = int(inter["label"].sum())
    wrongly_cold = int((items["first_ts"] < items["first_ts_window"]).sum())
    no_meta = int((~items["has_meta"]).sum())
    sparsity = 1 - n_rows / (n_users * n_items) if n_users and n_items else float("nan")
    if stats["missing_verified"]:
        odd.append(f"{stats['missing_verified']} rows had no verified_purchase flag (treated as False)")
    if stats["missing_rating"]:
        odd.append(f"{stats['missing_rating']} rows had no rating (kept, label 0)")
    if mstats["meta_duplicate_ids"]:
        odd.append(f"{mstats['meta_duplicate_ids']} duplicate parent_asin rows in metadata "
                   "(kept the first)")
    if mstats["meta_malformed_lines"]:
        odd.append(f"{mstats['meta_malformed_lines']} malformed metadata lines skipped")
    if n_items and no_meta / n_items > 0.2:
        odd.append(f"{no_meta / n_items:.0%} of items have no metadata")
    if agg["positives_rating_only"] and \
            agg["positives_lost_to_verified_rule"] / agg["positives_rating_only"] > 0.2:
        odd.append("the verified rule removes more than 20% of positives")

    def pct(a, b):
        return f"{100 * a / b:.1f}%" if b else "n/a"

    lines = [
        f"## ETL run ({'SAMPLE' if sample else 'FULL'}) {time.strftime('%Y-%m-%d %H:%M')}",
        (f"- Timestamp unit: **{unit}** (config said {d.get('timestamp_unit')}). "
        f"All dates in file: {_date(min_ts)} .. {_date(max_ts)}."),
        f"- Window ({d['window_years']}y back from latest review): {_date(cutoff)} .. {_date(max_ts)}.",
        (f"- Lines read {stats['lines_read']:,}; malformed {stats['malformed_lines']:,}; "
        f"valid rows {stats['valid_rows']:,}."),
        (f"- Dropped at read: missing timestamp {stats['missing_timestamp']:,}, implausible "
        f"timestamp {stats['implausible_timestamp']:,}, missing item_id {stats['missing_item_id']:,}, "
        f"missing user_id {stats['missing_user_id']:,}."),
        f"- Outside window: {stats['valid_rows'] - agg['rows_after_window']:,} rows dropped.",
        f"- Duplicate (user,item) dropped: {agg['rows_after_window'] - agg['rows_after_dedupe']:,}.",
        (f"- Positives (rating>={d['positive_min_rating']}): without verified rule "
        f"{agg['positives_rating_only']:,}, with verified rule {agg['positives_with_verified']:,}; "
        f"verified rule drops {agg['positives_lost_to_verified_rule']:,} "
        f"({pct(agg['positives_lost_to_verified_rule'], agg['positives_rating_only'])}). "
        f"prefer_verified={d['prefer_verified']}."),
        (f"- User filter (>= {d['min_user_positives']} positives): users {agg['users_before_filter']:,} -> "
        f"{agg['users_after_filter']:,}; rows {agg['rows_after_dedupe']:,} -> "
        f"{agg['rows_after_user_filter']:,}."),
        f"- User subsampling (max {d['max_interactions']:,}): rows {rows_before:,} -> {n_rows:,}.",
        (f"- FINAL: {n_rows:,} rows, {n_users:,} users, {n_items:,} items, {n_pos:,} positives, "
        f"sparsity {sparsity:.6f}."),
        f"- Items with NO metadata: {no_meta:,} ({pct(no_meta, n_items)}) (kept, has_meta=False).",
        (f"- Items whose GLOBAL first_ts is earlier than their first in-window interaction "
        f"(would have been wrongly called cold): {wrongly_cold:,} ({pct(wrongly_cold, n_items)})."),
        f"- Items in global first_ts file but not in final data: {len(global_first) - n_items:,}.",
    ]
    if sample:
        lines.append("- WARNING: sample run; first_ts is only global within the sample.")
    lines += [f"- ODD: {o}" for o in odd]
    text = "\n".join(lines)
    print("\n" + text)
    if notes_path:
        with open(notes_path, "a", encoding="utf8") as f:
            f.write("\n" + text + "\n")
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return {"rows": n_rows, "users": n_users, "items": n_items, "positives": n_pos,
            "no_meta": no_meta, "wrongly_cold": wrongly_cold, "unit": unit,
            "stats": dict(stats), "clean": dict(agg), "odd": odd}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", help="override yaml, e.g. configs/dev_small.yaml")
    ap.add_argument("--sample-lines", nargs="?", type=int, const=-1,
                    help="sample run on data/raw/*.sample.jsonl (optional N = lines to read; "
                         "default data.sample_lines)")
    ap.add_argument("--resume", action="store_true", help="reuse a finished pass over the reviews")
    ap.add_argument("--keep-work", action="store_true", help="keep intermediate bucket files")
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = args.sample_lines
    if n == -1:
        n = cfg["data"]["sample_lines"]
    run(cfg, sample_lines=n, resume=args.resume, keep_work=args.keep_work)


if __name__ == "__main__":
    main()
