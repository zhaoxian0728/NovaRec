# Evaluation metrics + unit tests FIRST

- **Day:** Day 3
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** docs/05_evaluation_spec.md, src/novarec/eval/metrics.py, tests/test_metrics.py
- **Done when:** metrics.py + passing tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/05_evaluation_spec.md, src/novarec/eval/metrics.py and tests/test_metrics.py first.

Implement the metrics in novarec.eval.metrics. They run locally only (CPU, toy data); no Colab.

SCALAR FUNCTIONS (binary relevance, formulas from docs/05)
- recall_at_k(ranked, relevant, k): hits in the top k divided by |G_u|, where |G_u| = len(relevant), the FULL number of relevant items (not capped at k).
- ndcg_at_k(ranked, relevant, k): DCG / IDCG. DCG = sum over ranks r <= k of rel_r / log2(r + 1). IDCG is computed from min(|G_u|, k) ideal hits at the top ranks.
- If the list is shorter than k, use what is there. k <= 0 raises a clear error.
- If the user has NO relevant items, return NaN (never 0) so that the user is skipped, as docs/05 says for slices.
- Entries equal to -1 in the recommendations are padding (the Popularity model produces them): ignore them, and never count them as hits.
- If the same item appears twice in one list, count it once. Recall must never be above 1.

VECTORISED FUNCTIONS
- Add recall_at_k_batch and ndcg_at_k_batch (or similar names). Input: an int array ranked [n_users, K] of item indices (same numbering as artifacts/features/item_index.json) and a list of per-user relevant sets (same user order). Output: one float64 score per user, with NaN for users who have no relevant items.
- Use array operations, not Python loops over the catalog. For example, turn the relevant sets into one sorted array of keys (user_row * n_items + item) and test the recommendations against it with np.isin; mask padding (-1) and duplicate entries. A loop over users only to build the keys is fine.
- Returning per-user scores is required, because the bootstrap resamples users.
- Add a small helper that averages scores with np.nanmean and also returns how many users were counted (non-NaN).
- Use int64 for the keys (user_row * n_items + item), because the values go above 2 billion and overflow int32.

DOCSTRING
In the ndcg docstring, explain NDCG in 5 plain lines with a worked example: one relevant item at rank 3 gives DCG = 1/log2(4) = 0.5, IDCG = 1, so NDCG = 0.5.

TESTS (tests/test_metrics.py; the existing hand-computed tests must keep passing)
Add:
- empty relevant set returns NaN for both metrics (user skipped, not zero), and the batch versions give NaN in the same place.
- k larger than the list works.
- duplicates in the list count once and recall <= 1.
- -1 padding is ignored and is never a hit.
- more relevant items than k: recall uses the full |G_u| and IDCG uses min(|G_u|, k) (hand-computed example).
- a random-data test where the batch results equal the scalar results for every user (NaN in the same places).

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md.