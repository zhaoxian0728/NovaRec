# Ranker feature builder with leakage unit test

- **Day:** Day 7
- **Where it runs:** LOCAL (code + toy tests). The full run happens in 07b.
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md (Stage 2), docs/04_data_and_split_spec.md (Ranker windows), src/novarec/ranking/features.py, tests/test_ranker_leakage.py, src/novarec/data/split.py, src/novarec/data/features.py, scripts/train_windows.py
- **Done when:** Leakage-tested feature builder.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

FIRST: check every assumption in this prompt against the real code (column names, time units, what categories.npz and cat_vocab.json contain, the split helpers). If something does not match, say so in the plan before writing code.

Implement `build_ranker_table(candidates, interactions, items, as_of, labels=None, content=None, item_index=None)` in src/novarec/ranking/features.py. One output row per (user, candidate), same rows and same order as `candidates`.

HARD RULE: every statistic uses only events with ts < as_of. Never use average_rating, rating_number, review text, or any count from as_of onwards.

DEFINITIONS
- positive = label 1. history = the user's positives with ts < as_of.
- cold = the item's GLOBAL first_ts >= as_of. For a cold item, the only thing the table may reveal is that it is cold; never expose its future first_ts.

FEATURES (float32, missing stays NaN)
- Retrieval: tt_score, rank, content_cos (copied from the candidates file). No MF score.
- Item: log1p of positives before as_of; positives in the 30 days before as_of; age in days since first_ts (NaN if cold); is_cold; category id.
- User: history length; days since the user's last interaction of any rating; mean log1p popularity of the history items.
- User x item: share of the history in the same leaf category as the candidate; cosine between the candidate and the user's most recent positive (break ties in time by item_id).

CATEGORY IDS
- Feature files are fitted per window, so their category ids can mean different things in T0, T1 and T2. The ranker trains on one window and scores another. So build ids from the category NAMES in items, with one fixed sorted list that is the same for every window. Category names are listing metadata, not behaviour, so this is not leakage.
- For the category id use the first level that varies between items. The top level is probably always "Sports & Outdoors"; check this and tell me. Use the leaf category for the share feature. Unknown = NaN.

OTHER RULES
- content is that window's content.npy, with rows given by item_index.json. If content, categories or first_ts are not provided, the matching features are NaN (the existing leakage test passes items with only item_id).
- labels, when given, are the (user, item) positives of the label window. Add y = 1 or 0. y is never a feature. Keep the list of feature names in one constant that 07b reuses.
- Vectorised pandas / numpy, no row loops. It must handle about 4.4 million rows on a normal Colab machine, so avoid repeated string columns where possible.

TESTS (toy data)
- The existing test in tests/test_ranker_leakage.py passes.
- Features do not change when events at or after as_of are changed, deleted or added, or when a cold item's first_ts moves to another future time.
- An event exactly at as_of is ignored; an event just before it is used.
- is_cold, age, 30-day count, category share and last-item cosine match values worked out by hand.
- The same category name gets the same id for two different as_of values.
- Row count and order match the candidates, features are float32, y is correct.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.