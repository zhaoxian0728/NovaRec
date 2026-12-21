# Popularity baseline + shared recommend interface

- **Day:** Day 2
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** src/novarec/models/base.py, popularity.py
- **Done when:** Working Popularity retriever + tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `Popularity` (score = number of train positives per item, computed on the retriever's training window). `recommend(user_ids, k, seen)` returns item indices for the FULL eligible catalog best-first, with each user's seen items removed. Make it vectorised (no per-user Python loops over the catalog).
Tests: toy data; seen items excluded; cold items score 0 and only appear after all positive-count items.
Do not write the evaluation code here (that is Day 3); just return recommendations. If evaluation code already exists, run it and print popularity's numbers per slice.
