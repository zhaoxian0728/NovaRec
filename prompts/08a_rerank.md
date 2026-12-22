# MMR re-ranker and optional rules (validation only)

- **Day:** Day 8
- **Where it runs:** code + toy tests LOCAL; full validation run on COLAB (CPU)
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, docs/01 section 6, docs/02 (Stage 3), docs/05, configs/default.yaml, configs/final.yaml, src/novarec/rerank/mmr.py, tests/test_mmr.py, scripts/run_ranker.py, src/novarec/eval/
- **Done when:** toy tests pass, and the Colab run gives the stage A/B/C/D table and the chosen lambda.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. VALIDATION ONLY: never build, load or score anything for the test window (labels at or after T2). Do not retrain any model. Before coding, check every assumption below against the real code and tell me what does not match.

INPUTS
- artifacts/ranked_T1.parquet (Day 7b: user_id, item_id, tt_rank, ranker_score, ranker_rank)
- artifacts/features/T1/ (content.npy, categories.npz) and artifacts/item_index.json at its existing path
- the interim parquet files and cutoffs.json, loaded with the existing helpers
- reports/val_ranker.csv, or its copy in artifacts/results/, for the sanity check
Stop with a clear error that names the script to run if one is missing.

PART 1: src/novarec/rerank/mmr.py
1. mmr(scores, content, k=10, lam=0.85) for one user. It returns positions into the input. Input rows are in ranker order.
   - Min-max scale scores per user to [0, 1]. If all scores are equal, use 0 for all.
   - Greedy: pick the item with the highest lam * s_hat - (1 - lam) * (max cosine to the items already chosen). For the first pick the cosine term is 0.
   - Ties go to the item that is earlier in the input. lam=1.0 must return the ranker order exactly.
   - An item with an all-zero content vector has cosine 0 to everything.
2. A batch version for many users at once, in chunks, float32. It must give the same result as the one-user function (test this on random data).
3. apply_rules: input is one user's full list of 100 in MMR order. Settings come from cfg["rerank"] (category_cap, cold_floor).
   - Category cap: walk down the list and fill the top 10 with at most category_cap items per leaf category. Leaf id 0 (unknown) is not capped. If fewer than 10 items fit, fill the rest from the skipped items in order.
   - Cold floor: if the top 10 has no cold item but the 100 has one, put the cold item with the best ranker score in slot 10. It must still respect the cap after the old slot-10 item is removed; if it does not, try the next best cold item; if none fits, change nothing.
   - Cold means global first_ts >= T1, using the existing split code. Do not write a second definition.
4. Every stage returns all 100 items: its new top 10 (or full MMR order), then the remaining items in a fixed order. No item is lost or repeated. evaluate() needs at least 100 columns, and Recall@100 must not change.

PART 2: scripts/run_rerank.py (validation only, no test option)
Use all validation users from prepare_window, as run_ranker.py does. Reuse its helpers; do not copy code.
Stages:
- A = Two-Tower order
- B = ranker order
- C = B + MMR, for lam 0.7, 0.85 and 1.0
- D = C at the chosen lam + both rules
Report for each stage: Recall@10, NDCG@10 and Recall@100 for all / cold / longtail / warm / no_positive_history with CIs, using the shared evaluate(). Also intra-list diversity, distinct leaf categories, cold share and coverage of the top 10.
Paired differences with CIs: C-B for each lam, D-C and D-B, for NDCG@10 and Recall@10 in every slice. Also a paired CI for the change in per-user diversity (C-B and D-C), using the existing paired bootstrap function.

CHOOSING LAMBDA (rule fixed before seeing any numbers; do not change it and do not add other values)
- A lam below 1.0 qualifies if both are true: overall NDCG@10 is at least 98% of stage B's, and the paired CI of the diversity change is above 0.
- Pick the qualifying lam with the highest diversity. If none qualifies, pick 1.0 (MMR off) and say plainly that criterion 5 does not hold on validation.
- Rules: use_rules = true if stage D's overall NDCG@10 is at least 98% of stage B's, otherwise false. Report stage D either way.
Print the numbers behind both decisions.

SANITY CHECKS (stop if one fails)
- C at lam=1.0 is exactly the same as B for every user.
- Every stage has the same set of items per user, and Recall@100 is identical per user.
- Stages A and B match val_ranker.csv within 0.0001 for every metric and slice.
- In stage D no known leaf category appears more than category_cap times in the top 10, except where the list had to be filled from skipped items. Print how many users needed that.

OUTPUTS
- reports/val_rerank.csv (one row per stage and slice, with CIs, differences and the beyond-accuracy numbers)
- reports/figures/val_rerank.png (x = diversity, y = overall NDCG@10, one labelled point per stage)
- Print the exact block to add to configs/final.yaml, for example:
rerank:
  mmr_lambda: 0.85
  use_rules: true
Do NOT edit configs/final.yaml from the script; I will add the block myself. Add use_rules: true to the rerank section of configs/default.yaml with a short comment. Change no other setting.

NOTEBOOK: notebooks/08a_rerank_val.ipynb (new; leave 08_final_test.ipynb alone)
Same setup cells as 07_ranker.ipynb, then: git pull, run scripts/run_rerank.py, copy the CSV and PNG to artifacts/results/ and show them. Last cell: drive.flush_and_unmount(), then print "Safe to close".

TESTS (toy data, CPU)
- tests/test_mmr.py passes unchanged.
- Batch and one-user MMR agree; ties and equal scores keep the ranker order; zero content vectors work.
- Category cap: normal case, unknown category, and the fill-from-skipped case.
- Cold floor: cold item already in the top 10 (no change), swapped into slot 10, blocked by the cap, and no cold item in the 100.
- Each stage keeps the same 100 items.
- The lambda rule picks correctly when both, one or none of the values qualify.
- The full toy run writes the outputs, has no test-window option, and does not change final.yaml.

FINISH
Run pytest and ruff check src tests scripts. Append 3-5 lines to reports/notes.md (code + toy tests, no real numbers yet). Do not commit. Tell me what did not match this prompt, and list exactly which numbers I should paste back after the Colab run.