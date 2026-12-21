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

## ETL run (SAMPLE) 2026-12-21 22:17
- Timestamp unit: **ms** (config said ms). All dates in file: 2001-08-03 03:26 .. 2023-03-19 05:00.
- Window (3y back from latest review): 2020-03-19 05:00 .. 2023-03-19 05:00.
- Lines read 100,000; malformed 0; valid rows 100,000.
- Dropped at read: missing timestamp 0, implausible timestamp 0, missing item_id 0, missing user_id 0.
- Outside window: 61,663 rows dropped.
- Duplicate (user,item) dropped: 168.
- Positives (rating>=4): without verified rule 31,434, with verified rule 22,956; verified rule drops 8,478 (27.0%). prefer_verified=True.
- User filter (>= 3 positives): users 13,310 -> 2,142; rows 38,169 -> 15,713.
- User subsampling (max 50,000): rows 15,713 -> 15,713.
- FINAL: 15,713 rows, 2,142 users, 13,130 items, 12,333 positives, sparsity 0.999441.
- Items with NO metadata: 10,455 (79.6%) (kept, has_meta=False).
- Items whose GLOBAL first_ts is earlier than their first in-window interaction (would have been wrongly called cold): 3,684 (28.1%).
- Items in global first_ts file but not in final data: 49,167.
- WARNING: sample run; first_ts is only global within the sample.
- ODD: 80% of items have no metadata
- ODD: the verified rule removes more than 20% of positives

## Day 1c: EDA code (written locally, full run still to do on Colab)
- Added `novarec.data.eda`, `tests/test_eda.py` (11 tests) and filled `notebooks/01_etl_eda.ipynb`; pytest and ruff clean.
- Smoke-run on the SAMPLE only (numbers meaningless): code runs end to end. Full numbers (cold users per window, no-positive-history size, raw-file check) come from running the notebook on Colab.
- Assumption: window start = midnight UTC of the earliest interaction's day; cold takes precedence over the other slices.


## Day 2a: split code (local, toy data)
- Implemented `novarec.data.split` (cutoffs, windows, slices, targets, history, seen, eligible catalog). `compute_cutoffs`, `classify_items` and the target logic moved out of `eda.py`; eda now imports them, so there is one copy.
- `tests/test_split_leakage.py` now has 13 toy-data tests (calendar T0, no future in windows/history, 5 vs 6 positives, no-positive-history, low rating = seen but not history).
- Full numbers still to come: run `python scripts/run_split.py` on Colab (writes artifacts/cutoffs.json, prints window sizes, slice counts, cold-user count and a PASS/FAIL check vs eda).
