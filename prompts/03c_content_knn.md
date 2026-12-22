# Content-kNN baseline and first full results table

- **Day:** Day 3
- **Where it runs:** LOCAL (write + toy tests) / COLAB CPU (full validation run)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md, docs/05_evaluation_spec.md, src/novarec/models/content_knn.py, src/novarec/models/popularity.py, scripts/run_popularity.py
- **Done when:** First validation results table for 2 baselines (Popularity, ContentKNN).

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `ContentKNN` in novarec.models.content_knn, following the interface in models/base.py.

MODEL
- Content vectors: artifacts/features/{window}/content.npy for the retriever's cutoff window (validation uses C = T1, so artifacts/features/T1/), with item numbering from the shared artifacts/features/item_index.json. Do not build new vectors.
- User profile = mean of the content vectors of the user's POSITIVE items (rating >= 4) with ts < C, then L2-normalised.
- Score = cosine similarity between the profile and every item in the eligible catalog (full catalog, cold items included).
- Remove the user's seen items (any interaction before C, via split.seen_items). Return the top k item indices, best first.
- Memory: do not build a users x catalog matrix for all users at once. Process users in chunks (matrix multiply per chunk, top-k per chunk with argpartition), float32.
- Users with no positive before C get a padded list (-1), never an error.

SCRIPT: scripts/run_baselines.py
- Reuse the loading and evaluate flow from scripts/run_popularity.py (eda.load_full_outputs; fail clearly on sample-only data). Do not copy logic that can be imported.
- VALIDATION WINDOW ONLY (C = T1, validation catalog). Never run the test window; no flag to enable it (CLAUDE.md rule 4).
- Evaluate Popularity and ContentKNN with evaluate.evaluate. Print one table: slices all / cold / long-tail / warm / no-positive-history, with n_users, Recall@100, Recall@10 and NDCG@10, each with its 95% CI, and the unstable flag.
- Also print the paired difference ContentKNN minus Popularity per slice and metric, using compare().
- Print top-10 beyond-accuracy metrics for both models (coverage with at least 5 decimals).
- Save the table to reports/val_baselines.csv.
- Sanity checks to report: Popularity cold recall is 0, the Popularity row matches the earlier run (Recall@100 overall 0.0279), and ContentKNN cold recall is greater than 0. If ContentKNN cold recall is 0, stop and tell me.

TESTS (toy data)
- A user whose history is a single item gets that item's nearest neighbours first.
- Seen items are never returned.
- A cold item (no history) can appear in the list.
- A user with no positive history gets padding and no error.
- Chunked results equal unchunked results.
- The flow in run_baselines.py runs on toy data and returns validation only.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.