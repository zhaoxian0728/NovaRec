# Train the three final Two-Tower copies and export candidates

- **Day:** Day 6
- **Where it runs:** WRITE + toy tests LOCAL; RUN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Before starting:** 06a has finished on Colab and configs/final.yaml is committed.
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md (Time windows), docs/04_data_and_split_spec.md (Ranker windows), configs/final.yaml, src/novarec/data/split.py, src/novarec/models/two_tower.py, src/novarec/models/torch_base.py, src/novarec/models/content_knn.py, src/novarec/models/popularity.py, scripts/run_popularity.py, scripts/run_two_tower.py, scripts/tune_two_tower.py
- **Done when:** artifacts/final/two_tower_T{0,1,2}.pt, candidates_T0.parquet, candidates_T1.parquet and the candidate report.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick Day 6 in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

FIRST: check every assumption in this prompt against the real code, especially whether the split helpers and the catalog windows already support cutoff T0 with labels in [T0, T1). If something does not match, say so in the plan before writing code.

Write `scripts/train_windows.py`. It always reads configs/final.yaml and stops with a clear error if that file is missing.

MODELS (same settings for all three, saved in artifacts/final/)
- T1: do not retrain. Load the checkpoint named in final.t1_checkpoint, check that its settings match, and copy it to artifacts/final/two_tower_T1.pt.
- T0 (data with ts < T0) and T2 (data with ts < T2): train for exactly final.fixed_epochs epochs with no early stopping. T2 has no labels we may look at before Day 8, and T0 follows the same recipe so the copies match.
- Each copy uses its own window's content features (artifacts/features/{window}/), and only positives before its own cutoff.
- Support --resume. Skip a finished window only if its settings AND its number of epochs match final.yaml.
- Never write to artifacts/two_tower_T1.pt, artifacts/mf.pt, artifacts/ablation/ or artifacts/tuning/.

CANDIDATES (T0 and T1 only)
| File | Model | As of | Labels in | Used for |
|---|---|---|---|---|
| candidates_T0.parquet | T0 | T0 | [T0, T1) | training the ranker for validation |
| candidates_T1.parquet | T1 | T1 | [T1, T2) | scoring validation; training the final ranker on Day 8 |
- T2 candidates are NOT made here. Day 8 makes them, so nothing here reads the test window. Put the export in a function that Day 8 can reuse, but do not call it for T2.
- Users: everyone with at least 1 positive before the cutoff and at least 1 target in the label window, using the same rules as split.eval_targets. For T1 this is exactly the 43,584 validation users. Do NOT sample users here; Day 7 applies ranker.max_users when training.
- Top 100 per user from the full eligible catalog of that window (cold items included), with seen items (any interaction before the cutoff) removed. Work in chunks.
- Columns: user_id, item_id, rank (1 = best), tt_score, content_cos. content_cos is the cosine between the user's content profile and the item, computed the same way as ContentKNN with that window's vectors. Scores are float32.
- No label column: Day 7 adds labels. No MF score: MF was trained only at T1, and a ranker feature must be computed the same way in every window.
- Save in artifacts/.

REPORT (T0 and T1)
- Recall@100 per slice with 95% CIs using the shared evaluate(). Slices are relative to that window's own cutoff.
- Sanity check: the T1 numbers must equal the chosen run's row in the 06a table. If not, stop and tell me.
- Users with at least 1 positive in their top 100: number and share. Show the same for top 200 and top 500 as information only.
- Number of cold positives found in the top 100, and the cold share of all candidates.
- Expect a low share, because Recall@100 is only about 0.05. The ranker can learn only from T0 users with a positive in their 100, so if there are fewer than 2,000 of them, say so clearly and suggest options. Do not change anything without asking me.
- For T2 print only the number of training pairs and epochs.
- Save reports/candidate_report.csv.

NOTEBOOK
In notebooks/06_three_windows.ipynb add a "Day 6b" section after the tuning section: git pull, GPU check, `!python scripts/train_windows.py --resume`, then copy the report to artifacts/results/.

DOCS
In docs/02_architecture.md: remove the MF score from the ranker features, show the final models under artifacts/final/, and say that candidates_T2 is created on Day 8. Change nothing else there.

TESTS (toy data, CPU)
- Candidates have no seen items and no duplicates per user, ranks start at 1 without gaps, and cold items can appear.
- Changing events at or after a window's cutoff does not change that window's trained weights.
- T0 and T2 train for exactly fixed_epochs; a checkpoint with a different epoch count is not skipped.
- candidates_T2.parquet is not created and no test-window metric is printed.
- Every T1 evaluation user has candidates.
- Existing checkpoints outside artifacts/final/ are unchanged; the same seed gives the same candidates.
- A missing final.yaml gives a clear error.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run it in the notebook and which numbers to paste back.