# NovaRec: project instructions for Claude Code

A recommender system on Amazon Reviews 2023 (Sports and Outdoors): retrieval, ranking, then re-ranking. The focus is on brand-new ("cold") items. Read `docs/architecture.md` first, then `docs/data-and-split.md` and `docs/evaluation.md` before touching data or metrics.

## Where things are
| Folder | What |
|---|---|
| `src/novarec/` | The package: `data`, `models`, `ranking`, `rerank`, `eval`, `serve`, `utils` |
| `scripts/` | One command-line script per pipeline step, grouped as `data`, `retrieval`, `ranking`, `evaluation`, `serving` |
| `tests/` | Tests on toy data, in the same groups |
| `configs/` | `default.yaml`, with the final choices in `final.yaml` |
| `reports/` | Published result tables and figures. `run_log.md` is written by the scripts and ignored by git |
| `data/`, `artifacts/` | Large files, ignored by git |
| Version 2 | `configs/v2.yaml`, `notebooks/v2_on_cloud_gpu.ipynb`, tables in `reports/v2/`, large files in `artifacts/v2/`. Overview in `docs/architecture.md` |

## Definitions (follow exactly)
- **Cold item at cutoff C:** its GLOBAL `first_ts` (column in `items.parquet`) is >= C. Never infer cold from the windowed or subsampled interactions.
- **Long-tail / warm:** count of POSITIVE interactions with ts < C. 1 to 5 = long-tail, more than 5 = warm. Items with first_ts < C but 0 positives before C go in a separate "no-positive-history" bucket.
- **Cutoffs:** T0 < T1 < T2 from the calendar span of the kept window, with sizes from `configs/default.yaml`. Never hard-code dates.
- **Which cutoff trains which run:** validation trains on data before T1. The final test refits on train + validation, so its cutoff is T2. T0 and T1 start the ranker's label windows.
- **Targets and users:** a target counts only if the item has metadata (`has_meta=True`). A user is evaluated only with at least 1 positive before the cutoff.

## Hard rules (never break)
1. **No leakage.** Features use only events with `ts < as_of`. TF-IDF and SVD are fit on train-period items only. Never use `average_rating`, `rating_number` or review text as features. Never filter items by future counts.
2. **One evaluation function** (`novarec.eval.evaluate`) for every model, against the full eligible catalog, with already-seen items removed. No sampled negatives.
3. Report cold, long-tail and warm separately, with bootstrap 95% CIs (users resampled 1,000 times). Model comparisons are paired. Flag a group with under about 1,000 users as unstable.
4. Tune on validation only. **The test set has been scored once and is final.** Never score it again or change the published numbers in `reports/`.
5. Positives = rating >= 4, with the verified-purchase rule from the config. Unobserved pairs are unknown, not negatives. Item id = `parent_asin`.
6. Stream the raw files line by line; never load them into memory. Use float32 and Parquet.
7. Settings live in `configs/`, not in the code. Seed everything (`utils/seed.py`).
8. Every metric, split and feature function needs a unit test on toy data.
9. Report negative results honestly.
10. **The check group of version 2 (one half of the validation users) has been scored once and is final.** Never score it again.
11. **The rating files of the relevance check are locked** (`my_ratings.csv` and `ai_ratings.csv` in `artifacts/v2/step5d/`). Never change, add or replace a rating.

## Commands
```
pip install -r requirements.txt
pip install -e .
pytest
ruff check src tests scripts
python -m uvicorn novarec.serve.api:app
```

## Working style
- Use plain words, define terms the first time (glossary in `docs/README.md`), and prefer simple code over clever code.
- Keep changes small. Add or adjust tests, and run `pytest` before saying a change is done.
- Training must be resumable (a checkpoint every epoch). Never overwrite existing files in `artifacts/` when trying a new idea; write to a new folder.
- Ask before deleting files or changing the split definition.
