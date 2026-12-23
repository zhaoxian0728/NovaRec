# 04 · Data & Split Spec

## Source
Amazon Reviews 2023 (McAuley Lab), category **Sports_and_Outdoors**: ~10.3M users, 1.6M items, 19.6M ratings. Hugging Face repo `McAuley-Lab/Amazon-Reviews-2023` (file names verified 19 Dec 2026):
- `raw/review_categories/Sports_and_Outdoors.jsonl` (~9.26 GB)
- `raw/meta_categories/meta_Sports_and_Outdoors.jsonl` (~4.13 GB)

Use the **raw** files, **not** the 5-core benchmark (5-core removes exactly the rare/new items we study).

Review fields: `rating, title, text, asin, parent_asin, user_id, timestamp, verified_purchase, helpful_vote`.
**Timestamp unit:** Unix **milliseconds** (13 digits), confirmed Day 1 (`data.timestamp_unit: ms`). The ETL still detects the unit from a sample and converts everything to Unix seconds.

## ETL steps
| Step | Rule |
|---|---|
| Global first review | While streaming the FULL reviews file (all years, all users, all ratings), record each item's earliest review time. Saved as `item_global_first_ts.parquet`. This defines cold items. Never compute it from windowed or subsampled data. |
| Acquire | Stream line-by-line (never load 9 GB). Keep needed columns only. Write Parquet. Keep recent window (last `data.window_years` years, measured back from the latest timestamp in the data). |
| Clean | item_id = `parent_asin`. Drop rows with missing ids/timestamps. Keep a user's **first** event per item (earliest timestamp). |
| Label | positive = rating ≥ 4 (prefer `verified_purchase` via `data.prefer_verified`; report how many rows that drops). Rows with label 0 stay in the file. Unobserved ≠ negative. |
| Filter | Users with ≥ 3 positives (counted over the whole window). **Never filter items by future counts.** If still large, subsample **users** (not events) to `data.max_interactions` with a fixed seed. The full run uses `max_interactions: 2000000`, so no users are subsampled (counts cover every user with ≥ 3 positives). |
| Metadata | Keep only item_id, title, features, description, categories, main_category. Items with no metadata keep their interactions and get `has_meta = False`. |
| Features | Category path + TF-IDF(title+features+description) → 128-d Truncated SVD, **fit on train-period items only**. Exclude `average_rating`, `rating_number`, price, images, review text. |

## Chronological split (global cutoffs)
```
 ─────────────────────────────────────────────────────────► time
 train (t<T1)                         │ val [T1,T2) │ test t≥T2
        ... ranker labels [T0,T1) ... │
 T0                                   T1            T2
```
- Cutoffs use the **calendar time span** of the kept window (not event counts): test = last `split.test_frac_time` (0.15) of the span; validation = the `val_frac_time` (0.10) before it; **T0** = last `ranker_frac_time` (0.10) of the *train* span (T1 − window start). Fractions come from `configs/default.yaml`; never hard-code dates.
- Tune on train→val; refit on train+val; report **test once**.
- A user's input history uses only events before the relevant cutoff. Evaluated users need ≥ 1 POSITIVE before the relevant cutoff (user cold-start out of scope), and only targets whose item has `has_meta = True` count.
- **Cold** (temporal) = the item's GLOBAL first review time `first_ts` (earliest review over all years and all users, computed before the window filter and before user subsampling) is at or after the training cutoff. **Long-tail** = 1–5 and **warm** = >5 POSITIVE interactions before the cutoff (rating ≥ 4, verified if `prefer_verified`). An item with `first_ts` < C but 0 positives before C is a separate **no-positive-history** bucket. Never define cold from the windowed or subsampled data: that would make old items, or items thinned by user subsampling, look new.
- Eligible catalog at test time = every item with metadata (`has_meta`) appearing in data up to end of test. Cold items compete with warm ones in the same ranking.
- **Which cutoff trains which run:** validation trains on t < T1; the final test refits on train+val, so its cutoff is T2. T0 and T1 are the ranker label windows.
- **Day-1 check:** count test users with ≥1 cold target. Under about 1,000 → numbers are unstable; widen the test window (`test_frac_time`).

## Ranker windows (one window back)
| Used for | Retriever trained on | Ranker candidates → labels | Scored on |
|---|---|---|---|
| Validation | t<T1 | fit t<T0 → labels in [T0,T1) | [T1,T2) |
| Test | t<T2 | fit t<T1 → labels in [T1,T2) | t≥T2 |
All ranker features are computed **as of window start**, never from events inside the window.

## Files produced
`data/interim/item_global_first_ts.parquet` — item_id, first_ts (global earliest review time, seconds).
`data/interim/interactions.parquet` — user_id, item_id, ts (seconds), rating, verified, label.
`data/interim/items.parquet` — item_id, title, features, description, categories, main_category, has_meta, first_ts (GLOBAL earliest review time), first_ts_window (earliest interaction in the final interactions).
`artifacts/cutoffs.json` — T0, T1, T2.
Raw & processed data stay out of git (see `.gitignore`); keep them on Drive/Kaggle.

## Sanity checklist (Day 1–2)
- [x] timestamp unit confirmed; range printed as dates
- [x] counts: users, items, positives, sparsity
- [x] % rows dropped by verified_purchase filter
- [x] items with no metadata (count)
- [ ] items whose global first_ts is earlier than their first in-window interaction (would have been wrongly called cold)
- [ ] items per slice (cold/long-tail/warm/no-positive-history) per window
- [x] test users with ≥1 cold target (number!)
- [ ] item filters never use future counts; the min-3-positives user filter is counted over the whole window (accepted user-level shortcut)