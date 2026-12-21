# Daily notes
Append what you did, key numbers, and surprises after each task. Record answers to every `[unverified]` item in the plan here (timestamp unit, number of test users with cold targets, size of the data after filtering, ...).

## Day 0

- Set up a local `.venv` (Python 3.11.9, Windows 11); `pip install -r requirements.txt && pip install -e .` worked with no changes (torch 2.16.0+cpu, faiss-cpu 1.16.1, xgboost 3.2.0).
- `pytest`: 3 passed, 8 skipped (the skips are stubs for Day 2, 3, 7, 8). `ruff check src tests`: 3 style errors (import order in `config.py` and `models/base.py`, one needless quote); fixed with `ruff --fix`, now clean.
- Surprise: the repo was already a git repo with a GitHub remote, so no `git init` was needed. The project lives in the nested `NovaRec/NovaRec` folder.
- No models implemented yet. `timestamp_unit: ms` in `configs/default.yaml` is still unverified (Day 1).
