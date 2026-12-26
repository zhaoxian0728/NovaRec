# Architecture

How the parts fit together. The formulas are in [methods.md](methods.md).

## Pipeline
```
Raw reviews+meta ─► ETL (stream, filter, join on parent_asin) ─► Time split (T0<T1<T2)
                                  │
                    Item features (category + TF-IDF→128-d SVD, fit on train items)
                                  │
   ┌───────────── Stage 1: Retrieval (compare 4 models, same split, same eval) ─────────────┐
   │ Popularity │ MF+BPR │ Content-kNN │ Hybrid Two-Tower (ID dropout + logQ)             │
   └────────────────────────────────────────┬──────────────────────────────────────────────┘
                                            ▼ top-100 per user
                     Stage 2: XGBoost ranker (LambdaMART, one group per user)
                                            ▼
                     Stage 3: MMR re-ranker (category cap + cold floor: tested, off) → top-10
                                            ▼
                         Serve: FAISS IndexFlatIP + FastAPI
```
Ranking and re-ranking only **re-order** the Two-Tower's top-100, so Recall@100 never changes after Stage 1; they are scored on top-10 quality.

## Where each part lives
Paths in the middle column are inside `src/novarec/`.

| Pipeline part | Code | Script that runs it |
|---|---|---|
| Download / ETL | `data/download.py`, `data/etl.py` | run them directly with `python -m` |
| Split + slices | `data/split.py` | `scripts/data/run_split.py` |
| Item features | `data/features.py` | `scripts/data/run_features.py` |
| Retrievers | `models/{popularity,mf_bpr,content_knn,two_tower}.py` | `scripts/retrieval/` |
| Metrics, CIs, diversity | `eval/` | `scripts/evaluation/final_test.py` |
| Ranker | `ranking/features.py`, `ranking/xgb_ranker.py` | `scripts/ranking/run_ranker.py` |
| Re-ranker | `rerank/mmr.py` | `scripts/ranking/run_rerank.py` |
| Serving | `serve/{index,pipeline,api}.py` | `scripts/serving/` |

## Models (math in plain words)
- **Popularity**: `s(u,i) = #train positives of i`. Bestsellers for all. Zero on cold items.
- **MF+BPR**: user vector `p_u`, item vector `q_i` (64-d). Loss `-log σ(s(u,i+) − s(u,i−))`: pull liked items closer than random ones. Weight decay is a separate AdamW step, not a penalty in the loss. Cold items have no trained `q_i`.
- **Content-kNN**: user profile = mean content vector of history; score = cosine. No training; treats cold = warm.
- **Hybrid Two-Tower**: user tower (user-ID emb + mean content of history → 2-layer MLP → L2-norm 64-d) and item tower (item-ID emb **or shared `e_UNK`** + category emb + content → MLP → L2-norm 64-d). Score = dot product.
  - **ID dropout**: during training replace the item-ID embedding by `e_UNK` with prob p∈{0.3,0.5}, so the model also learns from content. At inference every cold item uses `e_UNK`.
  - **Loss**: in-batch softmax with **logQ correction**: `logits = z_u @ z_i.T / τ − log q[item]`; diagonal is the positive. Corrects the bias that popular items appear as negatives more often.

## Stage 2: ranker features (all "as of" the window start)
| Group | Features |
|---|---|
| Retrieval | Two-Tower score; rank in the 100; content-kNN cosine |
| Item | log(1+train positives); positives in last 30 days; item age in days (NaN if cold); `is_cold`; category id of the first level below the root "Sports & Outdoors" (fixed sorted name list, same in every window) |
| User | history length; days since last event; mean log-popularity of history |
| User×item | share of history in item's category; cosine of item content with user's last item |

Excluded forever: `average_rating`, `rating_number`, review text (future leakage). Missing values stay NaN.
Training: `XGBRanker(objective="rank:ndcg")`, rows sorted by user, `qid=user`, early stopping on a 10% user hold-out. Users with no positive in their 100 are dropped (report how many).

## Stage 3: re-ranker
MMR greedy: `i* = argmax_{i∉S} [ λ·ŝ_i − (1−λ)·max_{j∈S} cos(c_i,c_j) ]`, ŝ = ranker score min-max scaled per user, λ ∈ {0.7, 0.85, 1.0} (1.0 = off). Rules: ≤3 per leaf category; if no cold item in top-10 but one in the 100, swap best cold into slot 10. Final choice on validation: λ = 0.85, rules off (`configs/final.yaml`).

## Time windows (who is trained on what)
| Used for | Retriever trained on | Ranker: candidates → labels | Scored on |
|---|---|---|---|
| Validation | t < T1 | retriever fit t<T0 → labels in [T0,T1) | [T1,T2) |
| Test (once) | t < T2 (refit) | retriever fit t<T1 → labels in [T1,T2) | t ≥ T2 |

So the Two-Tower is trained 3×: t<T0, t<T1, t<T2 (same settings).

## Serving request flow
`/recommend?user_id=` → look up the user's vector → FAISS exact top-(100+m), m = number of seen items → drop seen → features + XGBoost re-sort → MMR (rules off) → top-K with titles. User and item tower vectors (cold items included) are computed offline by `scripts/serving/export_serving.py`, so serving needs no PyTorch. Latency reported per stage (p50/p95).

## Artifacts (written under `artifacts/`, not in git)
`cutoffs.json`, `features/item_index.json`, `features/{T0,T1,T2}/content.npy`, `mf.pt`, `final/two_tower_T{0,1,2}.pt` (the three final Two-Tower copies), `candidates_{T0,T1}.parquet`, `ranker_val.json`, `test/` (`candidates_T2.parquet`, `ranker.json`, the frozen lists and `manifest.json`), `serving/` + `serving_bundle.zip`, `results/` (copies of the CSVs in `reports/`). The FAISS index is built in memory when the API starts, so it has no file. `interactions.parquet` and `items.parquet` are in `data/interim/`.

## Version 2 (offline only)
The API and everything above are version 1. Version 2 has no API and no measured speed. It was compared with version 1 on validation only (see [evaluation.md](evaluation.md#version-2-how-it-was-chosen-and-confirmed)).

```
Two-Tower (same as version 1): 75 ─┐
                                   ├─► 100 per user ─► average of 10 XGBoost rankers (18 clues) ─► MMR (λ = 0.85) ─► top-10
Text search with MiniLM vectors: 25 ┘
```

| Part | Code (in `src/novarec/`) | Script |
|---|---|---|
| Sentence vectors | `data/text_embeddings.py` | `scripts/retrieval/check_text_embeddings.py` |
| Mixing two candidate lists | `models/merge.py` | `scripts/retrieval/check_candidate_mix.py`, `scripts/ranking/compare_text_vectors.py` |
| Co-occurrence clues | `models/cooccurrence.py` | `scripts/ranking/compare_cooccurrence.py` |
| Text clues | `ranking/text_clues.py` | `scripts/ranking/compare_text_vectors.py` |
| Averaging rankers | `ranking/average.py` | `scripts/ranking/compare_averaged_rankers.py` |
| MMR setting | `rerank/mmr.py` (unchanged) | `scripts/ranking/choose_variety.py` |
| Choose and check group | `eval/user_groups.py` | `scripts/evaluation/confirm_version_2.py` |
| Relevance check | - | `scripts/evaluation/relevance_check.py` |
| Tried and dropped | `data/weaker_likes.py`, `models/weighted_two_tower.py` | `scripts/retrieval/check_weaker_likes.py`, `scripts/ranking/compare_list_lengths.py`, `scripts/ranking/compare_pair_methods.py` |

The settings are in `configs/v2.yaml`, on top of `default.yaml` and `final.yaml` (`v2_config.py`). [v2_on_cloud_gpu.ipynb](../notebooks/v2_on_cloud_gpu.ipynb) runs the steps in order. Large files go to `artifacts/v2/` (not in git) and tables to `reports/v2/`. No version 1 result file is changed.

## Design choices
| Choice | Why |
|---|---|
| Three stages instead of one model | A fast first stage can search 300,656 products. The slower ranker then only has to look at 100. |
| Split by time, not at random | A random split would let the model learn from reviews written after the ones it is tested on. |
| "New" means no review by anyone, in all years | About 71% of the products were first reviewed before the 3-year window. Counting only the window would wrongly call old products new. |
| Rank against the full catalog | Scoring against a small sample of products makes results look better than they are. |
| Everything a request needs is computed in advance | The API needs no PyTorch and no GPU, and answers in about 10 ms. |
| Exact FAISS search | It takes about 3 ms on this catalog, so an approximate index was not needed. |
