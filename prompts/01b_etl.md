# ETL: stream JSONL to filtered Parquet

- **Day:** Day 1
- **Where it runs:** LOCAL on the sample (develop + test); then COLAB/KAGGLE CPU for the full run
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md, src/novarec/data/etl.py, configs/default.yaml
- **Done when:** interactions.parquet, items.parquet, summary printed, tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `novarec.data.etl` exactly per docs/04_data_and_split_spec.md.
- `stream_reviews`: read JSONL line by line, keep only user_id, parent_asin (rename item_id), timestamp, rating, verified_purchase. Drop rows with missing ids/timestamps. First **detect and print the timestamp unit** (ms vs s) from a sample and convert to unix seconds; tell me the date range.
- Keep only the most recent `data.window_years` years of reviews.
- `stream_meta`: keep parent_asin, title, features, description, categories, main_category. Do NOT keep average_rating, rating_number or review text. Metadata may be missing for some items: report how many.
- `clean_and_filter`: keep the user's FIRST event per (user,item); label = rating >= 4 (prefer verified purchases; print how many rows that drops and ask me nothing, just report); keep users with >= 3 positives; if above `data.max_interactions`, subsample USERS (not events) with a fixed seed. Never filter items by future counts.
- Output `data/interim/interactions.parquet` and `items.parquet`; make it work in chunks so RAM stays low.
- CLI: `python -m novarec.data.etl --config configs/dev_small.yaml` for the sample.
- Unit tests on a tiny hand-made JSONL (dedupe, label, filter, ms->s conversion).
Print a summary: users, items, positives, sparsity, date range.
