# Popularity baseline + shared recommend interface

- **Day:** Day 2
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** src/novarec/models/base.py, popularity.py
- **Done when:** Working Popularity retriever + tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/04_data_and_split_spec.md, src/novarec/models/base.py and src/novarec/data/split.py first.

Implement `novarec.models.popularity.Popularity`: the simplest baseline, "recommend what is most popular". It also tests the pipeline end to end.

WHERE IT RUNS
Write the code and toy-data tests locally. The full data lives on my Google Drive, so do NOT stop when it is missing here. No Colab run is needed now; the real numbers come on Day 3, when the evaluation code exists.

FITTING
- Fit once per retriever cutoff C (T0, T1, T2, read from artifacts/cutoffs.json; never hard-code dates).
- Score of an item = number of POSITIVE interactions (label = 1) with ts < C. Do not use ratings, averages or review text.
- Reuse the helpers in split.py for the counting and the catalog. Do not copy that logic. Follow the interface in models/base.py.

CATALOG AND INDEXING
- The catalog is the eligible catalog for that window from split.eligible_catalog (has_meta=True and global first_ts before the window's end).
- Return item INDICES from the shared artifacts/features/item_index.json (rows sorted by item_id), so every model uses the same item numbering.

recommend(user_ids, k, seen)
- Returns, for each user, up to k item indices from the FULL eligible catalog, best first, with that user's seen items removed.
- "Seen" = ANY interaction before C, including low ratings (use split.seen_items).
- Memory rule: do NOT build a users x catalog score matrix (about 55,000 x 300,000 numbers, too big for Colab). Every user has the same popularity ranking, so sort the catalog once. For each user take the first k + (that user's number of seen items) entries and remove the seen ones, using array operations and chunks of users. No per-user Python loops over the catalog.
- Ties: all items with 0 positives tie (this includes every cold item). Break ties with a fixed order from a seeded permutation (seed from the config) so results are identical on every run. Say so in a comment.
- Cold items score 0, so they come only after every item that has at least one positive.

TESTS (toy data, no real files needed)
- Seen items are never returned.
- Items are ordered by positive count; a cold item (score 0) appears only after all items with positive counts.
- Only positives before C count: a positive at or after C and a low-rating event do not raise an item's score.
- The same seed gives the same ranking.
- k larger than the catalog does not crash.
- A user who has seen every item gets an empty or short list, not an error.
- The output indices match item_index.json.

NOTES
- Do not write the evaluation code here (that is Day 3). If evaluation code already exists, run it and print popularity's numbers per slice (cold / long-tail / warm / no-positive-history). Expect cold recall of about 0: that is the point of this baseline, and it shows why we need content features.
- Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md.
