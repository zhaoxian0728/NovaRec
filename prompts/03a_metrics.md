# Evaluation metrics + unit tests FIRST

- **Day:** Day 3
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** docs/05_evaluation_spec.md, src/novarec/eval/metrics.py, tests/test_metrics.py
- **Done when:** metrics.py + passing tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `recall_at_k` and `ndcg_at_k` (binary relevance, formulas in docs/05), then add vectorised versions that score a whole array of recommendations at once (users x K) against a list of per-user relevant sets, returning per-user scores (needed for bootstrap).
The tests in tests/test_metrics.py are hand-computed; make them pass and add: empty relevant set handling (user skipped, not zero), k larger than list, duplicates. Explain NDCG in 5 plain lines in the docstring with a worked example.
