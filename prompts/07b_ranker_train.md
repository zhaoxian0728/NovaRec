# Train the XGBoost ranker; score on validation

- **Day:** Day 7
- **Where it runs:** COLAB CPU high-RAM (or local if the table is small); GPU optional
- **Needs GPU:** No (optional)
- **Claude should read first:** plan section 4.6, src/novarec/ranking/xgb_ranker.py
- **Done when:** Validation ranker result with paired CIs, feature importance.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `train_ranker` and `rerank_candidates`.
- Build the training table from window [T0,T1) (candidates from model t<T0, features as of T0). Drop users with no positive in their 100 and print how many. If large, subsample users (config ranker.max_users).
- Sort rows by user id; `xgb.XGBRanker(objective="rank:ndcg", eval_metric="ndcg@10", ...)` with params from config; qid = user; early stopping on a 10% user hold-out (split by USER).
- Score VALIDATION: candidates from model t<T1 as of T1, ranker predictions re-sort each user's 100. Evaluate stage A (Two-Tower order) vs stage B (+ranker) with shared evaluate(): NDCG@10 and Recall@10 overall and per slice with PAIRED CIs for B-A. Also report cold share in top-10 and feature importance (gain) as a printed table + figure.
- Warn me clearly if cold NDCG@10 drops or if almost all gain is the Two-Tower score.
Save ranker_val.json and results/val_ranker.csv.
