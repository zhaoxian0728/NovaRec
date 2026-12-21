# ETL: stream JSONL to filtered Parquet

- **Day:** Day 1
- **Where it runs:** LOCAL on the sample (develop + test); then COLAB/KAGGLE CPU for the full run
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md, src/novarec/data/etl.py, configs/default.yaml
- **Done when:** interactions.parquet, items.parquet, summary printed, tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/04_data_and_split_spec.md and configs/default.yaml first. This is the most important step of the project, so favour correctness over speed, and tell me about anything that looks off in the data instead of silently fixing it.

Implement `novarec.data.etl` (stubs exist in src/novarec/data/etl.py).

INPUTS: data/raw/Sports_and_Outdoors.jsonl (reviews) and data/raw/meta_Sports_and_Outdoors.jsonl (metadata). For local dev use the *.sample.jsonl files or --sample-lines.

STEP 0 - timestamp unit and global item first-review time
- First detect the timestamp unit from a sample of lines (13 digits = ms, 10 = seconds). Use it for all conversions to Unix seconds. Print the unit and the min/max date as real dates, and write the unit to reports/notes.md.
- While streaming the FULL reviews file (all years, all users, all ratings, before any filter), record for every item_id (= parent_asin) its earliest timestamp in seconds. Save it as data/interim/item_global_first_ts.parquet (item_id, first_ts). This is the item's true first review time and later defines whether an item is "cold". Never compute it from windowed or subsampled data.
- On sample runs, print a warning that first_ts is only global within the sample; the real global first_ts exists only after the full run.

STEP 1 - stream reviews (never load the whole file)
- Read JSONL line by line (skip and count malformed lines). Keep only: user_id, parent_asin (rename item_id), timestamp, rating, verified_purchase. Drop rows with missing user_id, item_id or timestamp; count them.
- Keep only the most recent data.window_years years, measured back from the LATEST timestamp in the data (not today's date).

STEP 2 - clean
- Keep each user's FIRST event per (user_id, item_id) by earliest timestamp (tie: first row seen). Report duplicates dropped.
- Label: label = 1 if rating >= data.positive_min_rating; if data.prefer_verified is true, a positive must also have verified_purchase = True. Print how many rows this drops, and the positive count with and without the verified rule. Make no other decision; just report so I can switch the config flag.
- Rows with label 0 stay in the file (they are not "dislikes").

STEP 3 - filter users
- Keep users with at least data.min_user_positives positives (counted after labelling, within the window).
- If total interactions exceed data.max_interactions, subsample USERS (never individual events) with the fixed seed from the config, so a kept user keeps all their events. Print rows before and after.
- NEVER filter or drop items using their counts, ratings or anything from the future.

STEP 4 - metadata
- Stream the metadata file; keep only: parent_asin (as item_id), title, features, description, categories, main_category. Join features/description lists into plain text; keep categories as a list.
- Do NOT keep average_rating, rating_number, price, images or review text (they leak future popularity).
- Keep metadata only for items in the final interactions (read the final item set first, then stream metadata). Report how many items have NO metadata. Do not drop their interactions; add has_meta = False and empty text fields.
- Add first_ts = the item's GLOBAL first review time from STEP 0, and first_ts_window = its earliest timestamp in the final interactions.

MEMORY: the full data does not fit in RAM. Process in chunks. For the full run, split users into buckets by a hash of user_id so each bucket is independent (dedupe, labels and user filters are per user), write intermediate Parquet files, then combine. Stay under about 8 GB RAM (Colab). Use compact types.

OUTPUTS
- data/interim/interactions.parquet: user_id, item_id, ts (seconds), rating, verified, label
- data/interim/items.parquet: item_id, title, features, description, categories, main_category, has_meta, first_ts, first_ts_window
- data/interim/item_global_first_ts.parquet
- CLI: python -m novarec.data.etl --config configs/dev_small.yaml (sample) and python -m novarec.data.etl (full).

TESTS (tests/test_etl.py) on a tiny hand-made JSONL: ms to seconds; missing ids dropped; duplicate user-item keeps the earliest; label at 4; the verified rule; user filter at 3 positives; user-level (not event-level) subsampling with a fixed seed; no leaky columns in any output; has_meta handling; first_ts is GLOBAL (an item with a review before the window keeps that old first_ts, and an item whose reviews were all dropped by user subsampling still keeps its global first_ts); first_ts_window. Run pytest and ruff.

PRINT A SUMMARY and save it to reports/notes.md: lines read, malformed lines, rows dropped at each step with reasons, users, items, positives, sparsity, date range, items with no metadata, and the number of items whose global first_ts is EARLIER than their first in-window interaction (items that would have been wrongly called cold). Do not commit data files. Commit the code when tests pass; do not push.
