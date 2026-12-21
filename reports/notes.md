# Daily notes
Append what you did, key numbers, and surprises after each task. Record answers to every `[unverified]` item in the plan here (timestamp unit, number of test users with cold targets, size of the data after filtering, ...).

## Day 0

- Set up a local `.venv` (Python 3.11.9, Windows 11); `pip install -r requirements.txt && pip install -e .` worked with no changes (torch 2.16.0+cpu, faiss-cpu 1.16.1, xgboost 3.2.0).
- `pytest`: 3 passed, 8 skipped (the skips are stubs for Day 2, 3, 7, 8). `ruff check src tests`: 3 style errors (import order in `config.py` and `models/base.py`, one needless quote); fixed with `ruff --fix`, now clean.
- Surprise: the repo was already a git repo with a GitHub remote, so no `git init` was needed. The project lives in the nested `NovaRec/NovaRec` folder.
- No models implemented yet. `timestamp_unit: ms` in `configs/default.yaml` is still unverified (Day 1).

## Day 1a: download
- Implemented `novarec.data.download` (streaming, `--sample-lines`, `--resume`). Tested with a 1000-line sample from the real Hugging Face repo, plus 6 mocked-HTTP unit tests (pytest: 9 passed, 8 skipped).
- Checked the repo listing: both config paths exist and need no change (reviews 9,256,856,041 bytes; meta 4,132,263,769 bytes).
- [unverified] timestamp unit RESOLVED: `timestamp` is Unix milliseconds (sample range 1239588634000 to 1678482360501 = 2009 to 2023). `timestamp_unit: ms` in the config is correct.
- Sample files are saved as `*.sample.jsonl` so they cannot be mistaken for the full files. The ETL step must pick the right name.

## ETL run (SAMPLE) 2026-12-21 22:11
- Timestamp unit: **ms** (config said ms). All dates in file: 2009-04-13 02:10 .. 2023-03-10 21:06.
- Window (3y back from latest review): 2020-03-10 21:06 .. 2023-03-10 21:06.
- Lines read 1,000; malformed 0; valid rows 1,000.
- Dropped at read: missing timestamp 0, implausible timestamp 0, missing item_id 0, missing user_id 0.
- Outside window: 510 rows dropped.
- Duplicate (user,item) dropped: 1.
- Positives (rating>=4): without verified rule 391, with verified rule 222; verified rule drops 169 (43.2%). prefer_verified=True.
- User filter (>= 3 positives): users 110 -> 20; rows 489 -> 175.
- User subsampling (max 50,000): rows 175 -> 175.
- FINAL: 175 rows, 20 users, 175 items, 138 positives, sparsity 0.950000.
- Items with NO metadata: 174 (99.4%) (kept, has_meta=False).
- Items whose GLOBAL first_ts is earlier than their first in-window interaction (would have been wrongly called cold): 2 (1.1%).
- Items in global first_ts file but not in final data: 813.
- WARNING: sample run; first_ts is only global within the sample.
- ODD: 99% of items have no metadata
- ODD: the verified rule removes more than 20% of positives

## Day 1b: ETL
- Implemented `novarec.data.etl` (one streaming pass for global first_ts + user-hash buckets, per-bucket clean/label/user filter, user-level subsampling, metadata join). 12 new tests; pytest 22 passed, 8 skipped; ruff clean.
- Sample run (`--sample-lines`, 1000 lines) writes to `data/interim/sample/`; the numbers above are NOT meaningful (the sample metadata covers 2 of the sample items; 99% `has_meta=False`).
- Surprise: the verified rule drops 43% of sample positives (391 -> 222). Check this on the full data before deciding `prefer_verified`.
- Window is applied before dedupe (spec order), so a user's old review of an item does not hide their in-window review.
- Full run is still to do on Colab/Kaggle: `python -m novarec.data.etl`.
