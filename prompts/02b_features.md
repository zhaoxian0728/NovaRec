# Content features: TF-IDF to 128-d SVD

- **Day:** Day 2
- **Where it runs:** LOCAL (small) / COLAB CPU high-RAM (full)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md, src/novarec/data/features.py
- **Done when:** content_*.npy per window, item_index.json, fitted vectorizer/SVD.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `novarec.data.features.build_item_features`.
- Text = title + features + description; plus category path (categories list) as a separate categorical id (top-level category id and leaf category id).
- TfidfVectorizer(max_features, ngram_range from config) and TruncatedSVD(128) **fitted on items that appear in the TRAINING period only**; then transform ALL eligible items (including cold). L2-normalise rows (float32).
- Do NOT use average_rating, rating_number, review text.
- Return the matrix, an `item_id -> row index` mapping, and save content.npy, item_index.json, categories to artifacts/. Also save fitted objects with joblib so the API can embed a new item later.
- Handle missing text gracefully (empty string).
- Tests: shapes, unit norm, a cold item still gets a non-zero vector, and a test proving the vectorizer vocabulary comes from train items only.
Refit separately for each retriever cutoff (T0, T1, T2)? Decide and explain: my plan is to fit on items of the training period of each window, so write the function to take the fit-items list as an argument and add a helper that produces features for all three windows.
