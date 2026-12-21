# 05 · Evaluation Spec

## Principle
Every model reads the **same split** and is scored by the **same function** (`novarec.eval.evaluate`). Ranking is always against the **full eligible catalog** (no sampled-negative shortcut). Items the user already interacted with are removed.

## Metrics
- `Recall@K = |C_u^K ∩ G_u| / |G_u|`
- `NDCG@K = Σ_{r≤K} rel_r / log2(r+1) / IDCG@K` (binary relevance)
- Retrieval models: **Recall@100** (main), NDCG@10. Post-ranking stages: **NDCG@10, Recall@10**.

## Slices
Same metrics with `G_u` restricted to **cold / long-tail / warm** targets (definitions in CLAUDE.md: cold = global `first_ts` ≥ cutoff; long-tail = 1–5 and warm = >5 positives before it; items with 0 positives but `first_ts` < cutoff form a separate no-positive-history bucket). Users with no target in a slice are skipped for that slice. Only targets with `has_meta = True` count, and a user needs ≥ 1 positive before the cutoff. Always report the number of users with a cold target; under about 1,000, flag cold numbers as unstable.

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
See `01_product_and_project_design.md` §6. Fixed before looking at test.

## Results table template (README)
| Model | Cold R@100 | Long-tail R@100 | Warm R@100 | Warm NDCG@10 | All NDCG@10 |
|---|---|---|---|---|---|
| Popularity | | | | | |
| MF+BPR | | | | | |
| Content-kNN | | | | | |
| Hybrid Two-Tower | | | | | |

| Stage | NDCG@10 (all) | NDCG@10 (cold) | Diversity | Cold share@10 | Δ vs previous (paired CI) |
|---|---|---|---|---|---|
| A Two-Tower | | | | | – |
| B + XGBoost | | | | | |
| C + MMR | | | | | |
| D + rules | | | | | |
