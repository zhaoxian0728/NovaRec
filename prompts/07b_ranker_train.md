# Train the XGBoost ranker and score it on validation

- **Day:** Day 7
- **Where it runs:** WRITE + toy tests LOCAL; RUN on COLAB (CPU is enough)
- **Needs GPU:** No
- **Before starting:** 07a is finished and committed.
- **Claude should read first:** CLAUDE.md, docs/01_product_and_project_design.md (section 6), docs/02_architecture.md (Stage 2 and Time windows), docs/05_evaluation_spec.md, configs/default.yaml, configs/final.yaml, src/novarec/ranking/features.py, src/novarec/ranking/xgb_ranker.py, scripts/train_windows.py, scripts/run_baselines.py, scripts/run_popularity.py, notebooks/07_ranker.ipynb
- **Done when:** Validation ranker result with paired CIs and feature importance.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick Day 7 in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

FIRST: check every assumption in this prompt against the real code and the installed xgboost version. If something does not match, say so in the plan before writing code.

Implement `train_ranker` and `rerank_candidates` in src/novarec/ranking/xgb_ranker.py, and write `scripts/run_ranker.py`.

TRAINING (window T0)
- Use artifacts/candidates_T0.parquet, features as of T0 with T0 content, labels = positives in [T0, T1).
- Keep only users with at least 1 positive in their 100 candidates; print how many are kept and dropped. The Day 6b report says 2,839 kept of 35,945. If the real run differs, stop and tell me (toy tests can switch this check off).
- Filter users before building features, to save memory. Apply ranker.max_users after this filter.
- Hold out 10% of USERS (seeded) for early stopping. Sort by user; qid = user. No user may be in both parts.
- One model with settings fixed in advance; no search on validation. Only about 2,800 users can teach the ranker, so keep it small. Add to configs/final.yaml under ranker.params: max_depth 4, learning_rate 0.05, n_estimators 500, subsample 0.8, colsample_bytree 0.8. Objective, metric and early stopping come from default.yaml. Do not change other keys in final.yaml.
- Seed everything. Print the best iteration, and hold-out NDCG@10 for the Two-Tower order and for the ranker.
- Save artifacts/ranker_val.json and the feature names in order.

VALIDATION (window T1)
- Use artifacts/candidates_T1.parquet, features as of T1 with T1 content. Score all 43,584 users.
- Stage A = Two-Tower order. Stage B = the same 100 items sorted by ranker score (ties keep the Two-Tower order).
- Score both with the shared evaluate(): Recall@10 and NDCG@10 for all / cold / long-tail / warm / no-positive-history with 95% CIs, and paired CIs for B minus A.
- Sanity checks: Recall@100 is identical for A and B, and stage A matches the chosen run in artifacts/results/val_tuning.csv within 0.0001. If not, stop.
- Also report top-10 diversity, distinct leaf categories, cold share and coverage for A and B.
- Say in plain words whether criterion 4 of docs/01 holds on validation: overall NDCG@10 improves (paired CI above 0) and cold NDCG@10 does not clearly drop.
- Print a warning if cold NDCG@10 clearly drops, or if tt_score and rank together give more than 80% of total gain.
- VALIDATION ONLY. Never read labels or metrics from the test window; no option for it.
- Print the category check on the full data: the detected root name, how many items start with it, how many have no categories, how many are missing the root, and the number of second-level names. In the sample this was 2,641 of 2,675 with the root, 32 with no categories, 2 missing the root, and 20 second-level names.

OUTPUT
- reports/val_ranker.csv, reports/ranker_importance.csv and a bar chart reports/figures/ranker_importance.png (gain per feature).
- artifacts/ranked_T1.parquet: user_id, item_id, tt_rank, ranker_score, ranker_rank. Day 8 uses it.
- Do not write an interpretation of the numbers; I will read the real ones.

NOTEBOOK
Fill notebooks/07_ranker.ipynb: setup, git pull, `!python scripts/run_ranker.py`, copy the reports and figure to artifacts/results/, then a last cell that runs drive.flush_and_unmount() and prints "Safe to close".

TESTS (toy data, CPU)
- The full flow runs and writes every output.
- No user is in both the training and hold-out parts; users without a positive are dropped.
- Re-ranking keeps exactly the same items per user; ties keep the Two-Tower order.
- The training table uses only events before T0, and validation features only events before T1.
- The same seed gives the same ranking.
- Missing candidate files give a clear error; no test-window output.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run it in the notebook and which numbers to paste back.