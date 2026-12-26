# Evaluation

How every model is scored, the success criteria, and what was learned on the way to the final system. The final numbers are in the [README](../README.md#-results).

## Principle
Every model reads the **same split** and is scored by the **same function** (`novarec.eval.evaluate`). Ranking is always against the **full eligible catalog** (no sampled-negative shortcut). Items the user already interacted with are removed.

## Metrics
- `Recall@K = |C_u^K ∩ G_u| / |G_u|`
- `NDCG@K = Σ_{r≤K} rel_r / log2(r+1) / IDCG@K` (binary relevance)
- Retrieval models: **Recall@100** (main), NDCG@10. Post-ranking stages: **NDCG@10, Recall@10**.

## Slices
Same metrics with `G_u` restricted to **cold / long-tail / warm** targets (cold = global `first_ts` ≥ cutoff; long-tail = 1–5 and warm = >5 positives before it; items with 0 positives but `first_ts` < cutoff form a separate no-positive-history bucket). Users with no target in a slice are skipped for that slice. Only targets with `has_meta = True` count, and a user needs ≥ 1 positive before the cutoff. Always report the number of users with a cold target; under about 1,000, flag cold numbers as unstable.

## Confidence intervals
- Resample **users** 1,000×; 95% CI.
- Model comparisons: **paired** bootstrap (same users, both models); report CI of the **difference**.

## Stage comparison (same users, same candidates)
| Stage | Description |
|---|---|
| A | Two-Tower order |
| B | + XGBoost ranker |
| C | + MMR |
| D | + MMR + rules |

Report NDCG@10 and Recall@10 overall and per slice, paired CIs for **B−A** and **C−B**. Recall@100 is identical for A–D by construction.

## Beyond accuracy (top-10)
intra-list diversity; distinct leaf categories; share of cold items; catalog coverage. Also: cold share in top-100; endpoint latency p50/p95 per stage (retrieval / features+ranker / re-rank).

## ANN note
ANN recall (approx vs exact search) ≠ recommendation recall. We use exact FAISS, so ANN recall = 1; measure it only if HNSW is tried.

## Success criteria

Fixed before the test was scored.

| # | Criterion | Result |
|---|---|---|
| 1 | The hybrid Two-Tower beats ContentKNN on cold Recall@100 (paired 95% CI above 0) | **FAIL** |
| 2 | The hybrid's warm NDCG@10 is within about 5% of MF+BPR, or the CIs overlap | PASS |
| 3 | p95 API latency is under 50 ms on a CPU, for all three stages | PASS |
| 4 | The ranker raises overall NDCG@10 (paired CI above 0) without lowering it on cold items | PASS |
| 5 | MMR raises diversity and loses at most about 2% of NDCG@10 | PASS |

Numbers: [test_criteria.csv](../reports/test_criteria.csv) and [latency.csv](../reports/latency.csv).

## How the final system was chosen

All choices were made on validation. The test set was scored once, afterwards.

| Choice | What was tried | Decision and reason |
|---|---|---|
| Inputs of the Two-Tower | IDs only, text and category only, both | **Both.** Best overall Recall@100 (0.0478, against 0.0269 and 0.0435) |
| Share of item IDs hidden in training | 30%, 50% | **30%.** Better overall, and 50% did not help cold items |
| Popularity correction (logQ) | On, off | **On.** Without it, warm Recall@100 falls from 0.0910 to 0.0106, although cold rises from 0.0073 to 0.0134 |
| Learning rate, weight decay, temperature | 5 runs, one setting changed at a time | **0.001, 1.0, 0.05.** Small gains: overall +0.0017 [+0.0003, +0.0030], cold +0.0023 [+0.0002, +0.0045] |
| Ranker size | One small setting, not tuned | **Depth 4.** Only 2,839 people had a correct item among their 100 candidates to learn from |
| MMR balance (λ) | 0.7, 0.85, 1.0 (off) | **0.85.** The most variety while keeping at least 98% of the ranker's NDCG@10 (98.2%; 0.7 kept 93.8%) |
| Hand-set rules | At most 3 products per category, plus a new item if the top 10 has none | **Off.** Kept only 95.4% of NDCG@10. They showed more new items, but fewer of the right ones |

Tables: [val_two_tower.csv](../reports/val_two_tower.csv), [val_ablation.csv](../reports/val_ablation.csv), [val_tuning.csv](../reports/val_tuning.csv), [val_ranker.csv](../reports/val_ranker.csv) and [val_rerank.csv](../reports/val_rerank.csv). In `val_tuning.csv`, `first_run` is the model before tuning.

## Version 2: how it was chosen and confirmed

**Every number in this section is a validation result.** Version 2 was never scored on the test set, so do not compare these numbers with the test results above. The final comparison is in the [README](../README.md#version-2-validation).

- **Two halves.** The 43,584 validation users were split at random into a choose group and a check group of 21,792 people each (`novarec.eval.user_groups`). All choices used only the choose group.
- **Why.** If many ideas are tried on the same people, the best one can win partly by luck. The check group shows whether the choices also hold for people who did not influence them.
- **Rules first.** Each step had a decision rule in its script before its result was seen. "Clearly" means that the paired 95% CI does not include 0.
- **Frozen lists.** The lists of the check group were saved and locked first, then scored once. The check group may never be scored again.

**The steps (validation, choose group).** Numbers are paired differences in NDCG@10 over all items, unless the table says something else. Steps 1b to 3b were compared before MMR.

| Step | What was tried | Decision and reason |
|---|---|---|
| 1a | 25% or 50% of the 100 candidates from the TF-IDF text search | **Dropped.** They kept 91.7% and 79.9% of the overall Recall@100, and 95% was needed |
| 1b | 200 or 500 candidates for the ranker | **Dropped.** Against version 1: -0.0008 [-0.0013, -0.0002] and -0.0032 [-0.0040, -0.0025] |
| 1c | Another way to pair products in the ranker's training | **Dropped.** Best one against version 1: -0.0000 [-0.0004, +0.0003], and clearly lower on new items: -0.0007 [-0.0013, -0.0002]. From the printed output; the table is not in the repo |
| 2a | Three clues about products liked by the same people, one ranker | **Not enough alone.** Against version 1: +0.0001 [-0.0005, +0.0007], and clearly lower on new items: -0.0012 [-0.0020, -0.0005] |
| 2b | The average of 10 rankers, without and with these three clues | **Kept both.** With the clues: +0.0006 [+0.0001, +0.0011] against version 1, and +0.0005 [+0.0001, +0.0010] against the average without them |
| 3a | MiniLM sentence vectors instead of TF-IDF in ContentKNN | **Go on.** Recall@100: +0.0057 [+0.0042, +0.0075] overall and +0.0072 [+0.0022, +0.0126] on new items |
| 3b | Two clues from the sentence vectors, without and with 25 candidates from the new text search | **Kept both.** Together: +0.0016 [+0.0009, +0.0022] against version 1, and +0.0006 [+0.0001, +0.0012] against the clues alone |
| 4b | A Two-Tower that also learns from weaker likes, 3 seeds each | **Dropped.** Recall@100: -0.0002 [-0.0011, +0.0007] with unverified likes, and -0.0001 [-0.0010, +0.0009] with 3 star reviews too |
| 5a | MMR with λ = 0.7, 0.8, 0.85, 0.9, 0.95 and 1.0 (off) | **0.85.** The most variety while keeping at least 98% of NDCG@10 (98.5%; 0.8 kept 97.9%) |
| 5b | Speed test | **Skipped,** so there is no speed for version 2 |

**Step 5c, the confirmation (validation, check group).** Version 2 is confirmed if its NDCG@10 is clearly higher than version 1's overall, and not clearly lower on new items. Both were true: +0.0023 [+0.0016, +0.0031] overall and +0.0096 [+0.0066, +0.0128] on new items. A second look counted every later review as correct, not only likes, and gave almost the same overall difference: +0.0022 [+0.0015, +0.0030].

Tables, all in `reports/v2/`: [candidate_mix.csv](../reports/v2/candidate_mix.csv) (1a), [list_length.csv](../reports/v2/list_length.csv) (1b), [cooccurrence.csv](../reports/v2/cooccurrence.csv) (2a), [averaged_rankers.csv](../reports/v2/averaged_rankers.csv) (2b), [text_embeddings.csv](../reports/v2/text_embeddings.csv) (3a), [text_vectors.csv](../reports/v2/text_vectors.csv) (3b), [weaker_likes.csv](../reports/v2/weaker_likes.csv) (4b), [variety.csv](../reports/v2/variety.csv) (5a) and [confirmation.csv](../reports/v2/confirmation.csv) (5c).

### Relevance check (step 5d, validation)

This step asks if the top 10 makes sense to a reader. It is extra information and could not change the decision of step 5c. The [README](../README.md#version-2-validation) explains how it was done and shows the points of each system.

- **Result:** the difference between version 2 and version 1 is **not clear**: +0.007 [-0.003, +0.017] points. The check does not show that version 2 looks more relevant.
- **Points:** each person's top 10 gets the average of its ratings (1, 0.5 or 0). The score is the average over the 200 people, with the usual bootstrap.
- **Agreement:** weighted kappa is 0.698, on 95 products from 19 people. The weights are linear: "relevant" against "not" counts as twice the disagreement of "relevant" against "partly".
- **Limits:**
  - 200 people is below the limit of 1,000, so the result is marked unstable.
  - The person who rated is not an expert, and kappa from 95 products is uncertain.
  - Claude, the AI that rated, also helped to plan version 2.
  - Ten very common products were first rated by a default and then judged again for each person before scoring. The comparison with popularity is not fully blind.
  - A reader of titles may favour version 2, because it picks by similar text.
  - Borderline ratings could change a second time.
  - "Relevant" does not mean that the person would buy it.

Table: [relevance.csv](../reports/v2/relevance.csv). The rating files are locked: no rating may be changed or added.

## Reproducing the results

- Every step uses the seed in `configs/default.yaml`, but training on another GPU or library version can give slightly different weights.
- Some scripts compare their numbers with the published ones and **stop if they differ**, so that a wrong checkpoint can't slip through. If you retrain from scratch, a stop there can simply mean a different machine. The expected values are named constants at the top of the scripts (`EXPECTED_...`).
- `final_test.py` has three modes. `--rehearse` must reproduce the validation numbers. `--prepare` builds and locks the test lists and prints no scores. `--score` scores the locked lists, and refuses to do it twice unless told to.
