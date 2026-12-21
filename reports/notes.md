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
