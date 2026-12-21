# CLAUDE.md — NovaRec

Cold-start-aware retrieval → ranking → re-ranking on Amazon Reviews 2023 (Sports_and_Outdoors). 10-day build. Read `docs/01_product_and_project_design.md` first, then `docs/04_data_and_split_spec.md` and `docs/05_evaluation_spec.md` before touching data or metrics.

## The user
New to recommender systems. When you add or explain anything, use plain words, define terms the first time (see `docs/03_glossary.md`), and keep docstrings short and clear. Prefer simple, readable code over clever code.

## Layout
`src/novarec/{data,models,ranking,rerank,eval,serve,utils}`, `configs/*.yaml`, `tests/`, `notebooks/` (Colab/Kaggle GPU runs), `prompts/` (task prompts), `data/` & `artifacts/` (git-ignored).
Stubs raise `NotImplementedError("Day N")`; implement the one the current prompt names. Tests for unimplemented stubs auto-skip.

## Hard rules (never break)
1. **No leakage.** Chronological split with global cutoffs T0<T1<T2. Features use only events with `ts < as_of`. Item content features (TF-IDF/SVD) are fit on train-period items only. Never use `average_rating`, `rating_number`, or review text as features. Never filter items by future counts.
2. **One evaluation function** (`novarec.eval.evaluate`) for every model. Rank against the **full eligible catalog**; remove already-seen items. No sampled negatives for reporting.
3. Slices: cold (0 train interactions) / long-tail (1–5) / warm (>5). Report bootstrap 95% CIs (resample users, 1000×); model comparisons are **paired**.
4. Tune on validation only. **Test is run once**, at the end (Day 8).
5. Positives = rating ≥ 4. Unobserved pairs are unknown, not negatives. Item id = `parent_asin`.
6. Stream big files line-by-line; never load the 9 GB reviews into memory. Use float32 and Parquet.
7. Settings live in `configs/default.yaml`, not hard-coded. Seed everything (`utils/seed.py`).
8. Write a unit test on toy data for every metric / split / feature function **before** trusting model numbers.
9. Do not add Kafka/Spark/K8s/deep rankers/frontend/user cold-start (out of scope).
10. Report negative results honestly.

## Where code runs
Local VS Code (CPU): code, tests, small samples (`configs/dev_small.yaml`), MMR, FAISS, FastAPI. Colab/Kaggle: full ETL, MF+BPR and Two-Tower training (GPU), big ranker tables. Code must be **resumable** (checkpoint each epoch) and write artifacts to `artifacts/` (a Drive symlink on Colab). Each prompt states which.

## Commands
`pip install -r requirements.txt && pip install -e .` · `pytest` · `ruff check src tests` · `uvicorn novarec.serve.api:app --reload`

## Working style
- Do only the task in the prompt; keep diffs small; add/adjust tests; run `pytest` before saying done.
- After each task append 3–5 lines to `reports/notes.md` (what was done, numbers, surprises).
- If a plan item is marked `[unverified]` in the docs (timestamp unit, window sizes, user counts), check it on real data and record the answer in `reports/notes.md`.
- Ask before deleting files or changing the split definition.
