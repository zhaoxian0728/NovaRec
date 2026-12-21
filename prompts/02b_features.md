# Content features: TF-IDF to 128-d SVD

- **Day:** Day 2
- **Where it runs:** LOCAL (small) / COLAB CPU high-RAM (full)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md, src/novarec/data/features.py
- **Done when:** content_*.npy per window, item_index.json, fitted vectorizer/SVD.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/04_data_and_split_spec.md, docs/02_architecture.md and configs/default.yaml (features.*) first.

Implement `novarec.data.features` (build_item_features + a helper for all three windows).

WHERE IT RUNS
Write the code and toy-data tests locally. The full data (data/interim/items.parquet, artifacts/cutoffs.json) lives on my Google Drive, so do NOT stop when it is missing here. Add a script (scripts/run_features.py) or a notebook cell in notebooks/02_split_features.ipynb that I run on Colab (CPU) on the full data.

FIRST CHECK THE DATA SHAPE
Check which columns items.parquet has. Expected: item_id, title, features, description, categories, main_category, first_ts, has_meta. If title, features, description or categories are missing, STOP and tell me; do not re-run the ETL. Handle fields that are null, empty, or lists (join list items with spaces).

WHAT TO BUILD
- Text = title + features + description (joined with spaces). Missing text becomes an empty string.
- Category path (the `categories` list) becomes TWO categorical ids: top-level category id and leaf category id. Build the id vocabulary from the FIT items only. Any category not in that vocabulary maps to an "unknown" id (id 0), because a cold item can have a brand-new category.
- TfidfVectorizer(max_features and ngram_range from features.* in the config) and TruncatedSVD(features.svd_dim, random_state = config seed), both FITTED ONLY ON THE FIT ITEMS. Then TRANSFORM all items with has_meta=True (cold ones included). L2-normalise rows safely (no division by zero; use the existing l2_normalize), float32.
- Items with empty text keep a zero vector. Report how many there are.
- NEVER use average_rating, rating_number or review text.

WHICH ITEMS ARE "FIT ITEMS" (important)
For a cutoff C: fit items = items with has_meta=True and GLOBAL first_ts < C. Do NOT use "items that appear in the windowed interactions", because that would label old items as new, the bug we already fixed. Items with first_ts >= C are cold: they must NOT be in the fit, but they still get a vector through transform.

THREE FITS (my decision, explain it in plain words in the docstring)
Refit separately for each retriever cutoff, because each model trains only on data before its cutoff and must not know the future text:
- T0: for the ranker's validation retriever (trains before T0)
- T1: for the validation retriever and the ranker's test retriever (train before T1)
- T2: for the final test retriever (train+val, cutoff T2)
`build_item_features(items, fit_item_ids, cfg)` takes the fit-items list as an argument. A helper `build_all_windows(items, cutoffs, cfg, out_dir)` reads the cutoffs from artifacts/cutoffs.json (never hard-code dates) and builds all three. Use the SAME row order for every window (items sorted by item_id) so row i is the same item in T0, T1 and T2.

OUTPUTS (float32 for matrices)
For each window save to artifacts/features/T0/, T1/, T2/: content.npy, categories (the top-level and leaf id per item plus the vocabulary), and the fitted objects with joblib (vectorizer, svd) so the API can embed a new item later. Save one shared item_index.json (item_id -> row index) in artifacts/features/.

TESTS (toy data, no real files needed)
- shapes and dtype (float32); rows have unit norm (except empty-text items, which are zero).
- a cold item (first_ts >= C) with text still gets a non-zero vector.
- the vectorizer vocabulary comes from the fit items only: a word that appears only in a cold item's text is NOT in the vocabulary.
- the category vocabulary comes from fit items only: a cold item's new category maps to the unknown id.
- fit-item sets are nested: fit items for T0 are a subset of T1's, which are a subset of T2's.
- missing or empty text does not crash.
- the same seed gives the same matrix.

REPORT (print this when run on Colab, in plain words)
For each cutoff: number of fit items; vocabulary size; share of variance the 128 numbers keep; number of items with empty text; share of cold items (first_ts >= C) that have a non-zero vector; and a spot check that prints 5 cold items with their 3 nearest neighbours by title, so I can see whether they make sense. Then append 3 to 5 lines to reports/notes.md.

Do only this task. Keep diffs small. Run pytest and ruff before saying done.
