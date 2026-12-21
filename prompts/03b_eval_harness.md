# Slices, paired bootstrap, diversity, one evaluate() function

- **Day:** Day 3
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** docs/05_evaluation_spec.md, src/novarec/eval/*
- **Done when:** Single evaluation entry point + CIs.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement:
- `bootstrap.bootstrap_ci` and `paired_bootstrap_diff` (resample USERS, 1000x, 95% CI, same resampled users for both models, seeded).
- `diversity`: intra-list diversity (1 - mean pairwise cosine), distinct leaf categories, cold share in top-10, catalog coverage.
- `evaluate.evaluate(recs, targets, slice_of_item, cfg)`: for slices all/cold/longtail/warm (plus no_positive_history if present in slice_of_item), restrict each user's relevant set to targets in that slice (skip users with none), compute Recall@100, Recall@10, NDCG@10 per user, return a tidy DataFrame with mean and CI, AND keep the per-user vectors so I can run paired comparisons later. Ranking is always over the full catalog. Also return the number of users per slice; flag the cold slice as unstable when under about 1,000 users.
- A helper `compare(eval_a, eval_b)` that returns the paired difference + CI per slice and metric.
Tests: toy example where the right answer is known by hand; paired CI > 0 for a clearly better model; users without slice targets are skipped.
