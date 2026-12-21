# 04 · Data & Split Spec

## Source
Amazon Reviews 2023 (McAuley Lab), category **Sports_and_Outdoors**: ~10.3M users, 1.6M items, 19.6M ratings. Hugging Face repo `McAuley-Lab/Amazon-Reviews-2023` (file names verified 19 Dec 2026):
- `raw/review_categories/Sports_and_Outdoors.jsonl` (~9.26 GB)
- `raw/meta_categories/meta_Sports_and_Outdoors.jsonl` (~4.13 GB)

Use the **raw** files, **not** the 5-core benchmark (5-core removes exactly the rare/new items we study).

Review fields: `rating, title, text, asin, parent_asin, user_id, timestamp, verified_purchase, helpful_vote`.
**Day-1 check:** timestamp looks like Unix **milliseconds** (13 digits) — confirm, then set `data.timestamp_unit` in `configs/default.yaml`.

## ETL steps
| Step | Rule |
|---|---|
| Acquire | Stream line-by-line (never load 9 GB). Keep needed columns only. Write Parquet. Keep recent window (~last 3 years). |
| Clean | item_id = `parent_asin`. Drop rows with missing ids/timestamps. Keep a user's **first** event per item. |
| Label | positive = rating ≥ 4 (prefer `verified_purchase`; report how many rows that drops). Unobserved ≠ negative. |
| Filter | Users with ≥ 3 positives. **Never filter items by future counts.** If still large, subsample **users** (not events) to ~200k–500k interactions. |
| Features | Category path + TF-IDF(title+features+description) → 128-d Truncated SVD, **fit on train-period items only**. Exclude `average_rating`, `rating_number`, review text. |

## Chronological split (global cutoffs)
```
 ─────────────────────────────────────────────────────────► time
 train (t<T1)                         │ val [T1,T2) │ test t≥T2
        ... ranker labels [T0,T1) ... │
 T0                                   T1            T2
```
- Test = last ~10% of time; validation = the 10% before; **T0** = last ~10% of *train* time.
- Tune on train→val; refit on train+val; report **test once**.
- A user's input history uses only events before the relevant cutoff. Evaluated users need ≥ 1 training event (user cold-start out of scope).
- **Cold** (temporal) = 0 interactions before the training cutoff; **long-tail** = 1–5; **warm** = >5.
- Eligible catalog at test time = every item with metadata appearing in data up to end of test. Cold items compete with warm ones in the same ranking.
- **Day-1 check:** count test users with ≥1 cold target. Too few → widen test window.

## Ranker windows (one window back)
| Used for | Retriever trained on | Ranker candidates → labels | Scored on |
|---|---|---|---|
| Validation | t<T1 | fit t<T0 → labels in [T0,T1) | [T1,T2) |
| Test | t<T2 | fit t<T1 → labels in [T1,T2) | t≥T2 |
All ranker features are computed **as of window start**, never from events inside the window.

## Files produced
`data/interim/interactions.parquet` — user_id, item_id, ts (seconds), rating, verified, label.
`data/interim/items.parquet` — item_id, title, features, description, categories, main_category, first_ts.
`artifacts/cutoffs.json` — T0, T1, T2.
Raw & processed data stay out of git (see `.gitignore`); keep them on Drive/Kaggle.

## Sanity checklist (Day 1–2)
- [ ] timestamp unit confirmed; range printed as dates
- [ ] counts: users, items, positives, sparsity
- [ ] % rows dropped by verified_purchase filter
- [ ] items per slice (cold/long-tail/warm) per window
- [ ] test users with ≥1 cold target (number!)
- [ ] no item/user filters use future information
