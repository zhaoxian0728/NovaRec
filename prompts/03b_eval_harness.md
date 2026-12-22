# Slices, paired bootstrap, diversity, one evaluate() function

- **Day:** Day 3
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** docs/05_evaluation_spec.md, src/novarec/eval/*
- **Done when:** Single evaluation entry point + CIs.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/05_evaluation_spec.md, src/novarec/data/split.py (eval_windows, eval_targets, item_slices, seen_items, eligible_catalog), src/novarec/eval/metrics.py and src/novarec/models/base.py first.

Implement the evaluation harness: bootstrap.py, diversity.py, evaluate.py. It runs locally on toy data (CPU). No Colab. The full data lives on my Google Drive, so do NOT stop when it is missing here.

ONE EVALUATION FUNCTION (CLAUDE.md rule 2)
Every model is scored by `evaluate.evaluate`. Ranking is over the FULL eligible catalog, with each user's seen items removed. No sampled negatives.

1) bootstrap.py
- bootstrap_ci(per_user_scores, n, level, seed): resample USERS with replacement, 1,000 times. Ignore NaN users. Each resample gives a mean; the CI is the 2.5th and 97.5th percentiles for level 0.95. Return (mean, lo, hi). n, level and seed come from the config (eval.bootstrap_samples, eval.ci_level, seed).
- paired_bootstrap_diff(scores_a, scores_b, ...): both arrays are over the SAME users in the same order. Draw ONE set of resampled user indices per resample and use it for both models. Skip users that are NaN in either array. Return (mean_diff, lo, hi) for A minus B, with the CI taken on the per-resample differences. Seeded.
- Vectorised (resample index matrix), not a Python loop over 1,000 resamples with per-user loops.
- Resample in chunks of about 100 draws so memory stays small.

2) evaluate.py
- evaluate(recs, targets, slice_of_item, cfg) where:
  recs = int array [n_users, K] of item indices (same numbering as artifacts/features/item_index.json); entries equal to -1 are padding and are passed through unchanged to the metric functions.
  targets = per-user relevant sets of item indices (the user's positive items in the evaluation window, built with split.eval_targets: has_meta=True targets only, users with at least 1 positive before the cutoff C).
  slice_of_item = item index -> "cold" / "longtail" / "warm" / "no_positive_history", computed with split.item_slices relative to the retriever's training cutoff C (validation C = T1, test C = T2; ranker windows use their own cutoff). Use the split.py functions; do not write a second copy of the slice logic.
- Slices: all, cold, longtail, warm, plus no_positive_history if it is present in slice_of_item. For each slice restrict every user's relevant set to targets in that slice. A user with none is skipped for that slice (NaN), never counted as 0.
- Metrics per user: Recall@100, Recall@10, NDCG@10. Use metrics.recall_at_k_batch and ndcg_at_k_batch only; never recompute metrics elsewhere. K (100 and 10) comes from the config (eval.k_retrieval, eval.k_rank).
- recs must have at least 100 columns. If a model returns fewer, raise a clear error, and report how many users have padding in their top 100.
- Return a tidy DataFrame: one row per (slice, metric) with n_users, mean, ci_lo, ci_hi, AND keep the per-user score vectors (a dict or an object attribute) so I can run paired comparisons later.
- Report the number of users per slice. Flag the cold slice as UNSTABLE when it has fewer than about 1,000 users (print a clear warning and add an `unstable` column).

3) compare(eval_a, eval_b)
- Return, per slice and metric, the paired difference (A minus B) with its CI. Both results must cover the same users in the same order; raise a clear error if not.

4) diversity.py (top-10 only)
- Intra-list diversity = 1 - mean pairwise cosine similarity of the content vectors of the top-10 items, averaged over users. Use the vectors from artifacts/features/{window}/content.npy for the SAME window as the cutoff (T0, T1 or T2), and the shared item_index.
- Distinct leaf categories per list, from the leaf category ids saved by features.
- Cold share in the top-10 = share of recommended items that are cold at C.
- Catalog coverage = number of distinct items recommended across all users divided by the catalog size.
- Skip -1 padding everywhere. A user with fewer than 2 valid items gets NaN for diversity (skipped).
- Print coverage with at least 5 decimals.

SANITY GUARD
Popularity's cold recall should be about 0. If a test or run with Popularity shows cold recall clearly above 0, the slice logic is wrong: stop and tell me.

TESTS (toy data, hand-computed answers)
- A tiny example where Recall@k and NDCG@k per slice are known by hand.
- Users without targets in a slice are skipped for that slice. A user who has ONLY cold targets is skipped for longtail and warm but counted in cold and all.
- A paired CI greater than 0 for a clearly better model (same users, A better than B), and a CI that includes 0 for two identical models.
- The same seed gives the same CI.
- Fewer than 100 columns raises an error; -1 padding passes through without becoming a hit.
- The unstable flag turns on for fewer than 1,000 cold users and off above.
- Diversity: identical vectors give 0, orthogonal vectors give 1; coverage and cold share match hand counts.
- Print the per-slice user counts in the test output.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md.
