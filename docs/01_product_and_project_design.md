# 01 · Product & Project Design

> Source of truth: *NovaRec Plan v3* (10-day build). This file turns the plan into a product/project design you can reference while coding.

## 1. The problem in one paragraph
Online shops recommend products by learning from what people bought/reviewed before. A **brand-new product has no history**, so classic recommenders (collaborative filtering) cannot give it a vector and never show it. That is the **cold-start problem**. NovaRec tests whether using a product's **content** (title, category, description) lets us recommend new items *without hurting* recommendations for established ones.

## 2. Product vision (what the system does, as a user sees it)
"Given a shopper (user id), show a first page of 10 products that are relevant, varied, and that include fairly-treated brand-new products."

Three stages (think *net → judge → editor*):
1. **Retrieval**: fast, rough: pull 100 plausible products out of 300,656 (Two-Tower + FAISS).
2. **Ranking**: slower, smarter: re-sort those 100 using many clues (XGBoost).
3. **Re-ranking**: final editor: stop 10 near-identical items; give new items a small fair chance (MMR; the extra hand-set rules were tested on validation and switched off).

### Users of this project
| Persona | Need |
|---|---|
| You (builder/learner) | A clear, finishable 10-day build that teaches modern recsys. |
| Reviewer / interviewer | A reproducible repo, honest numbers with confidence intervals, a live demo. |
| (Imagined) shop | New listings get discovered without hurting bestseller performance. |

## 3. Research questions
- **RQ1 (primary):** Does a content-aware **hybrid Two-Tower** improve **cold-item Recall@100** while keeping **warm-item NDCG@10** close to a collaborative baseline (MF+BPR), at acceptable latency?
- **RQ2:** Does an **XGBoost ranker** over the top-100 raise NDCG@10?
- **RQ3:** How much accuracy does **diversity / cold-exposure re-ranking** cost?

## 4. Scope
| Tier | Items |
|---|---|
| **Core (MVP)** | Popularity; MF+BPR; content-kNN; hybrid Two-Tower (ID dropout + logQ); XGBoost ranker; MMR re-ranker; full-catalog eval with warm/long-tail/cold slices + bootstrap CIs; FAISS exact; FastAPI demo |
| Optional | Category cap + cold-exposure floor in the re-ranker |
| Stretch | Sentence encoder vs TF-IDF+SVD; add-new-item-without-retraining; LightGBM vs XGBoost |
| Out of scope | Deep ranker, Kafka/Spark/K8s, polished frontend, **user** cold-start |

## 5. Deliverables
1. Reproducible data pipeline (raw → Parquet → splits → features).
2. Four retrievers: popularity, MF+BPR, content-kNN, hybrid Two-Tower.
3. XGBoost ranker + rule-based/MMR re-ranker.
4. Evaluation harness (sliced metrics, paired bootstrap CIs, diversity metrics).
5. FAISS exact search + FastAPI `/recommend` running all three stages (+ `/similar` if time).
6. README with results table + CIs and an honest limitations section.

## 6. Success criteria (fixed BEFORE looking at test numbers)
1. Hybrid **cold Recall@100** beats content-kNN, paired 95% CI of the difference > 0.
2. Hybrid **warm NDCG@10** within ~5% (relative) of MF+BPR, or CIs overlap.
3. **p95 API latency < 50 ms** on CPU (all three stages) for the chosen catalog size.
4. Ranker raises overall NDCG@10 over Two-Tower order (paired CI > 0) without lowering cold NDCG@10 beyond its CI.
5. MMR at chosen λ raises intra-list diversity while losing ≤ ~2% (relative) NDCG@10.

A negative result, honestly reported, is still a valid outcome.

## 7. Never-cut list vs. cut order
**Never cut:** leakage-safe split (incl. ranker window), the four retrievers, XGBoost ranker, sliced evaluation with CIs.
**Cut in this order if late:** (1) stretch → (2) HNSW/ANN comparison → (3) re-ranker rules (keep MMR) → (4) 2nd endpoint & demo polish → (5) hyper-parameter search breadth → (6) logQ ablation (keep logQ on) → (7) ID-only/content-only ablation.

## 8. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Ranker feature leakage | One feature function with an `as_of` time + unit test that tampering with future events changes nothing |
| Too few positives in the top-100 | Report candidate Recall@100 per window first; widen label window or use top-200 |
| Ranker buries cold items | Watch cold NDCG@10 + cold share; `is_cold` flag; exposure floor |
| Three Two-Tower trainings overrun | Same fixed settings; fewer epochs for the t<T0 copy |
| Ranker adds nothing | Report honestly; feature importance explains why |
| Ranking table too big for RAM | Subsample users; float32 |
| Colab session dies | Save every artifact to Drive (see `07_colab_kaggle_guide.md`) |

## 9. Honest limitations (carry into the README)
Reviews ≠ purchases; offline only (no A/B, no position bias fix); ranker learns "what was later reviewed" not "what was clicked"; diversity & cold-floor are hand-set rules; metadata is a single crawl snapshot (assumes new items are known at listing time); one category, one window; user cold-start not addressed.

## 10. Where code runs
| Work | Where |
|---|---|
| Writing code, unit tests, small-sample runs, API, MMR, metrics | **VS Code, local CPU** |
| Streaming the 9 GB file, big ETL | **Colab / Kaggle (CPU is fine, needs disk/RAM + fast network)** |
| MF+BPR, Two-Tower training (×3), embedding export | **Colab / Kaggle GPU** |
| XGBoost ranker, feature building | CPU (Colab high-RAM or local if table is small) |
| FAISS + FastAPI + latency benchmark | **Local CPU** (that's the point: p95 on CPU) |

Workflow: code in VS Code → push to GitHub → Colab/Kaggle clones the repo and runs the notebooks → artifacts saved to Google Drive / Kaggle dataset → pull small artifacts back for local serving.
