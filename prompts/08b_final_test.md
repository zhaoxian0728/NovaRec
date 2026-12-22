# Final refit and TEST numbers (scored once)

- **Day:** Day 8
- **Where it runs:** code + toy tests LOCAL; full run on COLAB (GPU for MF+BPR, High-RAM)
- **Needs GPU:** Yes, for the MF+BPR refit only
- **Claude should read first:** CLAUDE.md, docs/01 section 6, docs/02 (time windows), docs/04, docs/05, configs/default.yaml, configs/final.yaml, scripts/run_popularity.py, run_baselines.py, run_mf_bpr.py, train_windows.py, run_ranker.py, run_rerank.py, reports/notes.md
- **Done when:** toy tests pass; later, on Colab, the rehearsal passes and the test is scored once.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. All choices are FROZEN in configs/final.yaml. No tuning, no new settings, no search. You only write and test the code locally on toy data; I run it on Colab. Before coding, check every assumption below against the real code and tell me what does not match.

Write scripts/final_test.py with three modes. Reuse existing helpers; do not copy code.

SHARED PIPELINE (one code path for rehearsal and test; only the window changes)
| | rehearsal (validation) | test |
|---|---|---|
| Ranker training candidates | candidates_T0.parquet | candidates_T1.parquet |
| Ranker features as of / labels | T0 / [T0, T1) | T1 / [T1, T2) |
| Models used for scoring | trained on t < T1 | trained on t < T2 |
| Scored on | [T1, T2) | t >= T2 |
| Content and category features for scoring | features/T1 | features/T2 |
| Two-Tower | artifacts/final/two_tower_T1.pt | artifacts/final/two_tower_T2.pt |
Steps:
1. Ranker: the same procedure as Day 7b (keep users with at least one positive in their 100 candidates, seeded 10% user hold-out, early stopping, params from final.yaml). Expected kept users: rehearsal 2,839 of 35,945; test 3,371 of 43,584. Stop if different. Print best iteration.
2. Retrievers, top 100, seen items removed, full eligible catalog: Popularity, ContentKNN, MF+BPR, Two-Tower. MF+BPR is trained on positives before the scoring cutoff for exactly final.mf_fixed_epochs epochs, with no early stopping, and the weights after the last epoch are used. Its settings stay those of models.mf_bpr (it was never tuned). It must be resumable.
3. Two-Tower candidates with tt_score and content_cos, using export_candidates from train_windows.py. For the rehearsal reuse candidates_T1.parquet.
4. Stages: A = Two-Tower order, B = ranker, C = B + MMR at rerank.mmr_lambda, D = C + rules. The final system is C because use_rules is false; D is reported for comparison only. Every stage keeps the same 100 items.
Evaluation users are the window's users with at least one target, from the existing split code. Use that list only to decide whom to score, never as a feature.

MODE --rehearse (validation; can be repeated)
Run the full pipeline and compare with the known validation numbers. Stop on a mismatch:
- Recall@100 all / cold / longtail / warm: Popularity 0.0279 / 0 / 0 / 0.0530; ContentKNN 0.0146 / 0.0227 / 0.0141 / 0.0118; Two-Tower 0.0495 / 0.0096 / 0.0022 / 0.0922. Tolerance 0.0001.
- Stage A against reports/val_ranker.csv, tolerance 0.0001. Stage B against val_ranker.csv and stages C and D against val_rerank.csv, tolerance 0.0003 (small xgboost differences between machines are allowed). Compare the metric means in every slice. Look in reports/ first, then artifacts/results/.
- MF+BPR Recall@100: all within 0.002 of 0.0169 and warm within 0.004 of 0.0326 (it is retrained, so not exact).
Print every comparison. If all pass, write artifacts/rehearsal/rehearsal_ok.json with the date, the git commit and a hash of configs/final.yaml.

MODE --prepare (test window, NO metrics)
Refuse unless rehearsal_ok.json exists with the same final.yaml hash. Build and save the ranker, MF+BPR model, candidates and all recommendation lists for the test window. Each finished piece is saved to artifacts/ and skipped on a re-run, after checking that it was made with the same settings. Print only counts: users, users with fewer than 100 candidates, catalog size, and that stages A-D hold the same items per user. Expected test users: 10,174. Expected users with a cold target: 1,625. Stop if different. Do NOT print or save any accuracy number, hit count or label information about the test window. At the end write a manifest with a hash of every recommendation file and of final.yaml.

MODE --score (test window, ONCE)
- Refuse unless the manifest exists and all hashes still match.
- Refuse if artifacts/results/test_done.json exists, unless --i-know-this-is-the-test is passed. A repeat run must write to files ending in _rerun and never overwrite the first results.
- If a run crashed before test_done.json was written, it may be started again, because the recommendations are frozen.
- Load the saved lists and score them with the shared evaluate(). Nothing is trained or changed here.
Report:
1. Retrievers: Recall@100, Recall@10 and NDCG@10 for all / cold / longtail / warm / no_positive_history, with CIs and the number of users; paired differences Two-Tower minus each other retriever; share of cold items in the top 100.
2. Stages A-D: the same metrics; paired B-A, C-B, D-C and C-A; diversity (with paired CIs for C-B), distinct leaf categories, cold share and coverage of the top 10.
3. Success criteria from docs/01 section 6, as PASS or FAIL with the numbers:
   - 1: Two-Tower minus ContentKNN, cold Recall@100, paired CI above 0.
   - 2: Two-Tower warm NDCG@10 at least 95% of MF+BPR's, or their CIs overlap.
   - 3: latency, print "checked on Day 9".
   - 4: same rule and code as run_ranker.py.
   - 5: stage C NDCG@10 at least 98% of stage B's, and paired diversity change CI above 0.
Report failures as they are. Do not suggest or apply any fix.
Then write test_done.json (date, git commit, hashes) and print a short block of plain numbers that I can paste into reports/notes.md, including the run date.

OUTPUTS of --score
reports/test_retrieval.csv, reports/test_stages.csv, reports/test_criteria.csv, reports/figures/test_retrieval.png (Recall@100 per slice and model with CIs), reports/figures/test_stages.png (NDCG@10 per stage with CIs). Copy all of them to artifacts/results/ before writing test_done.json.

FILES THAT MUST NOT CHANGE
artifacts/mf.pt, artifacts/ranker_val*.json, artifacts/ranked_T1.parquet, artifacts/candidates_T0.parquet, artifacts/candidates_T1.parquet, artifacts/final/two_tower_T*.pt, artifacts/tuning/, artifacts/ablation/, configs/final.yaml. Rehearsal files go in artifacts/rehearsal/. Test models and lists go in artifacts/test/.

NOTEBOOK: notebooks/08_final_test.ipynb (replace the TODO cell, keep the title and setup cells)
1. git pull, then !python scripts/final_test.py --rehearse
2. !python scripts/final_test.py --prepare
3. A markdown cell: "Stop here. Check the rehearsal output before going on."
4. A cell with CONFIRM_TEST = False. Only if I change it to True does it run --score and show the CSVs and figures; otherwise it prints "Test not scored. Set CONFIRM_TEST = True to score once."
5. Last cell: drive.flush_and_unmount(), then print "Safe to close".
So "Run all" is always safe and never scores the test by accident.

TESTS (toy data, CPU, small settings)
- The full toy flow runs: rehearse, prepare, score, and writes every output.
- --prepare refuses without a passed rehearsal or after final.yaml changes. --score refuses without the manifest, after a recommendation file changes, and on a second run; with the flag it writes _rerun files and leaves the first results unchanged.
- The output of --prepare contains no metric names or accuracy numbers.
- Leakage: changing or deleting events at or after T2, while keeping the same evaluation users and catalog, does not change any model or recommendation list for the test window.
- Protected files are byte-identical before and after.
- MF+BPR trains exactly mf_fixed_epochs epochs, and resuming gives the same weights.
- Each criterion function returns PASS and FAIL correctly on made-up inputs.
- Expected-count and known-number checks can be switched off for toy tests by a function argument only, never by a command-line option.

FINISH
Run pytest and ruff check src tests scripts. Append 3-5 lines to reports/notes.md (code + toy tests, no real numbers). Do not commit. Tell me what did not match this prompt, and list what I should paste back after the rehearsal and prepare steps.