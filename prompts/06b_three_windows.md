# Train three Two-Tower copies and export top-100 candidates

- **Day:** Day 6
- **Where it runs:** COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** docs/04_data_and_split_spec.md (Ranker windows), notebooks/06_three_windows.ipynb
- **Done when:** two_tower_T{0,1,2}.pt, candidates_*.parquet, candidate-recall report.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Write `scripts/train_windows.py` that, with the SAME settings from configs/final.yaml, trains the Two-Tower on t<T0, t<T1 and t<T2 (fewer epochs allowed for the T0 copy if time is tight; document it). For each trained copy, export top-100 UNSEEN candidates per user for the window that needs them:
- model(t<T0) -> candidates for users, as of T0, labelled with positives in [T0,T1)  (ranker training for validation)
- model(t<T1) -> candidates as of T1, labelled in [T1,T2)  (ranker training for test)
- model(t<T0) and model(t<T1) also provide the candidates needed for scoring: val users scored with model(t<T1) as of T1; test users with model(t<T2) as of T2.
Save candidates_*.parquet: user_id, item_id, rank, tt_score, plus the content-kNN cosine and MF score if cheap (MF score NaN for cold). Print **candidate Recall@100 per window** and the number of users with >=1 positive in their 100. If that is low, tell me and suggest widening the window or taking top-200.
Checkpoint and resume; write everything to artifacts/ on Drive.
