# Refit and final TEST numbers (once)

- **Day:** Day 8
- **Where it runs:** COLAB/KAGGLE (GPU already trained; ranker on CPU)
- **Needs GPU:** Mostly no
- **Claude should read first:** docs/05_evaluation_spec.md, configs/final.yaml
- **Done when:** results/test_*.csv, success-criteria checklist.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

FREEZE all choices (configs/final.yaml). Write `scripts/final_test.py` that, in this order and without any further tuning:
1. Refit the ranker on window [T1,T2) (candidates from model t<T1, features as of T1) with the chosen settings.
2. Generate test candidates with model(t<T2) as of T2; score all four retrievers (popularity, MF+BPR refit on t<T2, content-kNN, Two-Tower) on TEST with shared evaluate(): Recall@100, NDCG@10 for all/cold/long-tail/warm with CIs.
3. Stage comparison A, B, C, D on test with paired CIs (B-A, C-B), plus diversity, distinct categories, cold share@10 and coverage.
4. Check the five success criteria from docs/01 section 6 and print PASS/FAIL for each with the numbers (criterion 3 latency is checked on Day 9).
Save results/test_*.csv and figures. This script is run ONCE; refuse to run again unless `--i-know-this-is-the-test` is passed, and log the date to reports/notes.md. Report negative results as they are.
