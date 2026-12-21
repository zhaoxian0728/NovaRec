# MMR re-ranker and optional rules

- **Day:** Day 8
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** plan section 4.7, src/novarec/rerank/mmr.py, tests/test_mmr.py
- **Done when:** Chosen lambda, validation stage table.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `mmr(scores, content, k, lam)` and `apply_rules`.
- MMR: greedy, scores min-max scaled per user to [0,1], `lam*s_hat - (1-lam)*max cosine to already chosen`; lam=1.0 must reproduce the ranker order exactly. Vectorised over the 100x100 cosine matrix.
- Rules (config-switchable): category cap (<=3 per leaf category) and cold exposure floor (if no cold item in the top-10 but one exists in the 100, put the best-scored cold candidate in slot 10).
- Evaluate stages A, B, C (lam in {0.7,0.85,1.0}), D (+rules) on VALIDATION: NDCG@10, Recall@10, intra-list diversity, distinct leaf categories, cold share@10, coverage; paired CIs for C-B. Choose lam on validation using criterion (5): max diversity gain with <= ~2% relative NDCG@10 loss; write it into configs/final.yaml.
Make tests/test_mmr.py pass and add tests for the two rules.
