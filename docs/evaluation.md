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

## Reproducing the results

- Every step uses the seed in `configs/default.yaml`, but training on another GPU or library version can give slightly different weights.
- Some scripts compare their numbers with the published ones and **stop if they differ**, so that a wrong checkpoint can't slip through. If you retrain from scratch, a stop there can simply mean a different machine. The expected values are named constants at the top of the scripts (`EXPECTED_...`).
- `final_test.py` has three modes. `--rehearse` must reproduce the validation numbers. `--prepare` builds and locks the test lists and prints no scores. `--score` scores the locked lists, and refuses to do it twice unless told to.
