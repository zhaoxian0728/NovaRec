# Daily notes
Append what you did, key numbers, and surprises after each task. Record answers to every `[unverified]` item in the plan here (timestamp unit, number of test users with cold targets, size of the data after filtering, ...).

## Day 0

- Set up a local `.venv` (Python 3.11.9, Windows 11); `pip install -r requirements.txt && pip install -e .` worked with no changes (torch 2.16.0+cpu, faiss-cpu 1.16.1, xgboost 3.2.0).
- `pytest`: 3 passed, 8 skipped (the skips are stubs for Day 2, 3, 7, 8). `ruff check src tests`: 3 style errors (import order in `config.py` and `models/base.py`, one needless quote); fixed with `ruff --fix`, now clean.
- Surprise: the repo was already a git repo with a GitHub remote, so no `git init` was needed. The project lives in the nested `NovaRec/NovaRec` folder.
- No models implemented yet. `timestamp_unit: ms` in `configs/default.yaml` is still unverified (Day 1).

## Day 1a: download
- Implemented `novarec.data.download` (streaming, `--sample-lines`, `--resume`). Tested with a 1000-line sample from the real Hugging Face repo, plus 6 mocked-HTTP unit tests (pytest: 9 passed, 8 skipped).
- Checked the repo listing: both config paths exist and need no change (reviews 9,256,856,041 bytes; meta 4,132,263,769 bytes).
- [unverified] timestamp unit RESOLVED: `timestamp` is Unix milliseconds (sample range 1239588634000 to 1678482360501 = 2009 to 2023). `timestamp_unit: ms` in the config is correct.
- Sample files are saved as `*.sample.jsonl` so they cannot be mistaken for the full files. The ETL step must pick the right name.

## Day 1b: ETL code
- Implemented `novarec.data.etl` (one streaming pass for global first_ts + user-hash buckets, per-bucket clean/label/user filter, user-level subsampling, metadata join). 12 new tests; pytest 22 passed, 8 skipped; ruff clean.
- Window is applied before dedupe (spec order), so a user's old review of an item does not hide their in-window review.

> SAMPLE runs below: ignore these numbers (the sample metadata covers few items, so "no metadata" and "verified rule" figures are meaningless). Real results are in the "Full ETL run" section further down.

## ETL run (SAMPLE) 2026-12-21 22:11
- 1,000 lines read; FINAL: 175 rows, 20 users, 175 items. Ignore.

## ETL run (SAMPLE) 2026-12-21 22:17
- 100,000 lines read; FINAL: 15,713 rows, 2,142 users, 13,130 items. 79.6% of items had no metadata because the sample metadata is tiny. Ignore.

## Full ETL run (real data), 2026-12-21
- Raw: 19,595,170 reviews, 0 malformed, timestamps in ms. Window = last 3 years: 2020-09-14 .. 2023-09-14.
- Verified-purchase rule drops 8.1% of positives, so prefer_verified stays true.
- max_interactions raised from 500,000 to 2,000,000 (the cap was dropping 58% of users). No subsampling now.
- FINAL: 1,211,462 rows, 235,719 users, 300,656 items, 1,048,835 positives, sparsity 0.999983. All items have metadata.
- About 71% of items have a global first review before the window, which is why cold must use the global first_ts.

## Day 1c: EDA (code + real data)
- Added `novarec.data.eda`, `tests/test_eda.py` (11 tests) and filled `notebooks/01_etl_eda.ipynb`; pytest and ruff clean. Full run on Colab done.
- Assumption: window start = midnight UTC of the earliest interaction's day; cold takes precedence over the other slices.
- Monthly volume drops sharply after 2023-03, because recent users haven't reached 3 positives yet.
- 20/20 spot-checked items: first_ts equals the earliest raw timestamp (PASS). All definition checks PASS.
- At a 10% test window only 519 test users had a cold target (< 1,000, unstable).
- Cold users by test fraction: 5% = 207, 10% = 519, 15% = 1,625, 20% = 4,689, 25% = 8,193.
- DECISION: test_frac_time = 0.15 (val stays 0.10, ranker 0.10).

## Day 2a: split (code + real data)
- Implemented `novarec.data.split` (cutoffs, windows, slices, targets, history, seen, eligible catalog). `compute_cutoffs`, `classify_items` and the target logic moved out of `eda.py`; eda now imports them, so there is one copy.
- `tests/test_split_leakage.py` has 13 toy-data tests (calendar T0, no future in windows/history, 5 vs 6 positives, no-positive-history, low rating = seen but not history).
- Cutoffs: T0 2022-09-22 12:49, T1 2022-12-13 14:14, T2 2023-04-02 00:08. Window end 2023-09-13.
- Users with >= 1 cold target: test 1,625, validation 6,374, ranker_A 5,008, ranker_B 6,374. All above 1,000.
- Test: 16,630 targets (1,874 cold, 4,470 long-tail, 8,448 warm, 1,838 no-positive-history) from 10,174 users.
- Consistency check vs EDA preview: PASS.
- Surprise: no-positive-history is about 11% of targets, so report it as its own slice.
## Day 2b: item features (code + toy tests; full run pending on Colab)
- Implemented `novarec.data.features` (`build_item_features`, `build_all_windows`) and `scripts/run_features.py`; 8 toy-data tests in `tests/test_features.py`.
- TF-IDF, SVD and the category vocab (id 0 = unknown) are refit per cutoff T0/T1/T2 on items with has_meta and global first_ts < cutoff; same row order (sorted item_id) in all windows.
- Sample-data smoke test only (not real numbers): neighbours of cold items look sensible; most sample items have no metadata, so many empty texts.
- TODO: run `python scripts/run_features.py` on Colab and record variance kept, empty-text counts and cold coverage here.


## Day 2b: item content features (real data, Colab CPU)
- Three separate fits, one per retriever cutoff, each on items with has_meta=True and global first_ts < cutoff. Cold items (first_ts >= cutoff) are transformed, never fitted.
- Fit items: T0 272,363 / T1 284,043 / T2 296,807. TF-IDF vocabulary 50,000 words and phrases; SVD to 128 numbers per item (float32, unit length).
- Variance kept by the 128 numbers: 15.7% (T0), 15.8% (T1), 15.8% (T2). Low but normal for text; it is a compact summary.
- Cold items: 28,293 (T0), 16,613 (T1), 3,849 (T2). 100% have a non-zero vector. Only 2 items have empty text.
- Spot check: nearest neighbours of cold items look sensible (hand warmers, swim caps, fishing rod holders, Okuma rods). A few weak matches, e.g. a FOCO shoe near a shirt.
- Surprise: the run takes about 30 minutes on Colab CPU. Outputs are in artifacts/features/{T0,T1,T2}/ plus a shared item_index.json (on Drive).
## Day 3a: Popularity baseline (code + toy tests; no real numbers yet)
- Implemented `novarec.models.popularity.Popularity`: score = positives before C, one sorted ranking per cutoff (T0/T1/T2 from cutoffs.json), seen items removed per user in chunks (no users x catalog matrix). Ties (all 0-positive and cold items) broken by a seeded permutation.
- `recommend` returns [n_users, k] item indices from item_index.json; short lists are padded with -1, so Day 3 evaluation must ignore -1.
- Added `ranker_A` / `ranker_B` options to `split.eligible_catalog` (T0 needs a catalog ending at T1); existing definitions unchanged.
- Per-slice numbers wait for Day 3 (evaluate is still a stub). Expect cold recall about 0.

## Day 3b: metrics (toy data, local CPU)
- Implemented `recall_at_k`, `ndcg_at_k` (per user) and `recall_at_k_batch`, `ndcg_at_k_batch` (all users at once, float64 per-user scores) plus `mean_ignoring_nan` (returns mean and number of users counted).
- Rules: user with no relevant items -> NaN (skipped, never 0); -1 padding is never a hit; a repeated item counts once; recall divides by the full |G_u|; IDCG uses min(|G_u|, k) ideal hits; k <= 0 raises ValueError.
- Choice: padding/repeated slots keep their rank position (ranks are not shifted up). Scalar and batch versions agree exactly on random data.
- Batch keys (row * n_items + item) are int64: with 60,000 users x 300,000 items they reach ~1.8e10, over the int32 limit. A test covers this size.

## Day 3c: evaluation harness (toy data, local CPU)
- Implemented `bootstrap_ci` / `paired_bootstrap_diff` (users resampled, index matrix in chunks of 100 resamples, seeded; NaN users skipped, paired version skips users NaN in either model), `evaluate.evaluate` + `compare`, and `diversity` (top-10 diversity, distinct leaf categories, cold share, coverage). Metrics come only from `metrics.py`; slice labels only from `split.item_slices`.
- `evaluate` reports Recall@100, Recall@10, NDCG@10 for all/cold/longtail/warm (+ no_positive_history if present); users with no target in a slice are NaN and skipped. Fewer than 100 columns raises; -1 padding passes through. Cold slice under 1,000 users is printed as UNSTABLE and flagged in an `unstable` column.
- Choices: leaf category id 0 (unknown) is not counted as a category; cold share is computed per user over valid top-10 slots (no valid slots = NaN, skipped), then averaged with nanmean; `compare` also refuses results whose NaN patterns differ.
- Sanity guard passed on toy data: Popularity cold Recall@100 = 0. No real-data numbers yet (full data is on Drive).


## Day 3d: Popularity baseline (real data, validation window)
- Run on Colab (CPU) with scripts/run_popularity.py. Validation window only: cutoff T1 = 2022-12-13 14:14, catalog 296,807 items. The test window was not run; that waits for Day 8 (CLAUDE.md rule 4).
- Recall@100 overall 0.0279; warm 0.0530; long-tail 0.0000; cold 0.0000; no-positive-history 0.0000.
- NDCG@10 overall 0.0025; Recall@10 overall 0.0043.
- Cold share in top-10 = 0, as expected: Popularity never recommends items with no past positives. This is the sanity check, and it passed.
- User counts per slice match the split: all 43,584, cold 6,374, long-tail 16,502, warm 26,405, no-positive-history 7,943.
- Coverage is about 0.0003 (about 100 distinct items out of 296,807), which rounds to 0.0000 in the table. Show more decimals for this metric next time.
- Surprise: none. These are the expected low numbers for the weakest baseline; later models must beat them.

## Day 3e: ContentKNN + validation baseline script (code + toy tests; no real numbers yet)
- Implemented `novarec.models.content_knn.ContentKNN`: taste vector = mean of the content vectors of the user's positives before C (de-duplicated per item), L2-normalised; score = cosine against the full eligible catalog (cold items included); seen items removed; users handled in chunks of 512 (argpartition top-k, float32), padded with -1 when there is no positive history or too few unseen items.
- Added `scripts/run_baselines.py` (validation window, C = T1 only; no test option): Popularity vs ContentKNN with CIs, paired ContentKNN-minus-Popularity differences, top-10 beyond-accuracy (5 decimals), table saved to `reports/val_baselines.csv`. Reuses `run_popularity.run_window` (now takes `model_cls`).
- The real run needs the full data (Colab): `python scripts/run_baselines.py`. Checks it prints: Popularity cold R@100 = 0, Popularity overall R@100 = 0.0279, ContentKNN cold R@100 > 0 (exits with an error if 0). Not run locally, so no real numbers yet.

## Day 3f: Baselines on validation (C = T1, full data)
- Run on Colab with scripts/run_baselines.py; test window not run. All sanity checks PASS.
- Recall@100 all / cold / long-tail / warm: Popularity 0.0279 / 0.0000 / 0.0000 / 0.0530; ContentKNN 0.0146 / 0.0227 / 0.0141 / 0.0118.
- Paired diff (ContentKNN minus Popularity) is significant in every slice: positive on cold and long-tail, negative on warm and all.
- Top-10: diversity 0.73 (Popularity) vs 0.16 (ContentKNN); cold share 0 vs 0.048; coverage 0.00004 vs 0.46446.
- Takeaway: content-only recovers cold items but is weak on warm; later models must keep the cold gain and beat Popularity on warm.

## Day 4: MF+BPR (code + toy tests + local smoke run; no real numbers yet)
- Implemented `novarec.models.mf_bpr.MFBPR` (PyTorch): 64-d user/item vectors, loss -log sigmoid(s(u,i+) - s(u,i-)), AdamW. Trains only on positives with ts < C (T1). One negative per positive, drawn from items known at C (has_meta, first_ts < C; cold items never used), with 3 vectorised resamples of known positives. All settings come from `models.mf_bpr` in the config.
- Untrained items (cold, or no positive before C) get one fixed score (-1e9), so they rank below every trained item. Cold recall near 0 is expected. Early stopping uses the shared `evaluate` (Recall@100) on a fixed, seeded subset of 10,000 validation users. Checkpoints: artifacts/mf_last.pt every epoch, artifacts/mf.pt for the best epoch; `--resume` gives exactly the same weights as an uninterrupted run (tested).
- `scripts/run_mf_bpr.py` prints MF+BPR next to Popularity and ContentKNN (table with CIs, paired MF-minus-ContentKNN and MF-minus-Popularity differences, beyond-accuracy) and saves reports/val_mf_bpr.csv. Small refactors so nothing is copied: `run_popularity.prepare_window` / `score_window` and `run_baselines.report`.
- Local smoke run (sample, configs/dev_small.yaml, 2 epochs): pipeline and resume work end to end. 691 of 2,418 catalog items untrained. The numbers are meaningless at this size (205 users, model barely trained after 2 epochs). Real numbers wait for the GPU run of notebooks/04_mf_bpr.ipynb.

## Day 4: MF+BPR on validation (Colab GPU)
- 910,732 training positives, 222,986 users; 53,806 of 296,807 catalog items untrained (fixed score -1e9). Best epoch 5 of 8 (early stop); overfits after that.
- Recall@100 all / cold / long-tail / warm: MFBPR 0.0169 / 0.0000 / 0.0002 / 0.0326; Popularity 0.0279 / 0 / 0 / 0.0530; ContentKNN 0.0146 / 0.0227 / 0.0141 / 0.0118.
- Negative result: MFBPR is below Popularity on warm (paired diff -0.0204, CI excludes 0) and overall; above ContentKNN on warm (+0.0208).
- Top-10: diversity 0.749, cold share 0, coverage 0.011.
- Next: Day 5 Two-Tower; tune MF weight decay and dimension on validation on Day 6.

## Day 5: hybrid Two-Tower (code + toy tests + local smoke run; no real numbers yet)
- Implemented `novarec.models.two_tower.TwoTower` (any window T0/T1/T2, checkpoints two_tower_{window}[_last].pt). User tower = user ID + mean content of earlier liked items; item tower = item ID (or e_UNK) + leaf category + content; 2-layer MLPs, L2-normalised 64-d. ID dropout p from config. In-batch softmax with logQ (add-one smoothed item frequencies from training positives only); same item / same user elsewhere in the batch is masked. New config switches `use_id` / `use_content` for the 05b ablation.
- History rule: each training pair sees only that user's positives with ts strictly before the pair (never its own item, not same-timestamp items). At inference it sees all positives before C. A test checks every toy pair against a brute-force recomputation. Untrained items (691 of 2,418 on the sample) are scored through content + e_UNK.
- Refactor with a safety net: before moving the MF training loop / checkpoints / top-k into `models/torch_base.py`, I recorded MF losses, weight checksums and recs from commit 809a297, plus a v1 mf.pt fixture (tests/fixtures/mf_v1). All of these still match after the refactor, so MF behaviour and checkpoint keys are unchanged. Added `from_checkpoint=True`, so run_two_tower.py reuses mf.pt without retraining.
- Smoke run (sample, dev_small, 2 epochs): pipeline and --resume work. The numbers are meaningless at this size (205 users). Real numbers wait for the GPU run of notebooks/05_two_tower.ipynb.

## Day 5a: Hybrid Two-Tower on validation (Colab GPU)
- Best epoch 1 of 4 (early stop); overfits after epoch 1. 53,806 of 296,807 catalog items untrained (e_UNK + content).
- Recall@100 all / cold / long-tail / warm: TwoTower 0.0478 / 0.0073 / 0.0012 / 0.0910; Popularity 0.0279 / 0 / 0 / 0.0530; ContentKNN 0.0146 / 0.0227 / 0.0141 / 0.0118; MFBPR 0.0169 / 0 / 0.0002 / 0.0326.
- Paired: TwoTower beats MFBPR in every slice, and beats ContentKNN on all and warm; it is BELOW ContentKNN on cold, long-tail and no-positive-history (cold -0.0154).
- Cold Recall@10 = 0 and top-10 cold share 0.0002: cold items only appear deep in the top-100. Top-10 diversity 0.551, coverage 0.011.
- Next: Day 5b ablation (ID-only / content-only / hybrid, p=0.3 vs 0.5); Day 6 tune id_dropout, lr, weight decay.

## Day 5b: Two-Tower ablation (code + toy tests; no real numbers yet)
- Added `scripts/run_ablation.py`: id_only, content_only, hybrid_p05, hybrid_nologq train into `artifacts/ablation/{variant}/`; hybrid_p03 (the reference) is the Day 5a `two_tower_T1.pt`, loaded read-only. All variants share the seed, the config and the early-stopping subset.
- Choice: id_only uses id_dropout 0 (dropout needs content to fall back on), so it differs from the hybrid in 2 settings. id_dropout is unused in content_only (it has no IDs).
- Resumable: a variant is skipped when its last checkpoint says training ended and its best file is whole. Damaged files trigger a clean retrain. `--variants` runs a subset (the reference is always loaded for the paired differences).
- Writes reports/val_ablation.csv (with best_epoch) and reports/figures/val_ablation.png. Toy tests check that the main and mf checkpoints are never overwritten, that finished variants are skipped on a re-run, and that nothing is written for the test window. Real numbers wait for the GPU run (Day 5b cells in notebooks/05_two_tower.ipynb).

## Day 5b: Two-Tower ablation on validation (Colab GPU)
- Recall@100 all / cold / long-tail / warm: id_only 0.0269 / 0 / 0 / 0.0512; content_only 0.0435 / 0.0096 / 0.0062 / 0.0785; hybrid p0.3 0.0478 / 0.0073 / 0.0012 / 0.0910; hybrid p0.5 0.0459 / 0.0066 / 0.0013 / 0.0872; hybrid no-logQ 0.0109 / 0.0134 / 0.0118 / 0.0106.
- Content gives the cold signal and also lifts warm. IDs add warm accuracy. Hybrid p0.3 is best overall; p0.5 is slightly worse overall and no better on cold.
- Without logQ, warm collapses (-0.080) while cold (+0.006) and long-tail (+0.011) improve: a warm-vs-cold trade-off.
- Best epochs: id_only 1, content_only 8, hybrid p0.3 1, hybrid p0.5 1, hybrid no-logQ 2. Cold Recall@10 is 0.002 or lower in every variant.
- One seed only. Next: Day 6a tunes learning rate, weight decay and temperature on validation.

## Day 6a: Two-Tower tuning (code + toy tests; no real numbers yet)
- Added `scripts/tune_two_tower.py`: 5 new trainings, one setting at a time (lr 0.0003 / 0.0001, then weight_decay 1.0, then tau 0.05 / 0.1), each in `artifacts/tuning/{run}/`. The run name holds lr/wd/tau. The reference is the Day 5a `two_tower_T1.pt`, loaded read-only, and it must reproduce Recall@100 0.0478 / 0.0073 / 0.0012 / 0.0910 before any training starts.
- Pick rule after each stage: keep runs within 95% of the best warm NDCG@10, take the highest cold Recall@100, and switch only if the paired 95% CI is above 0 for cold or all Recall@100 and below 0 for neither. Ties and unclear wins keep the current pick.
- Outputs: reports/val_tuning.csv (CIs, best_epoch, settings, paired diffs vs Day 5a) and artifacts/results/final.yaml (models.two_tower lr/weight_decay/tau/id_dropout + final.fixed_epochs/t1_checkpoint). fixed_epochs sits outside models.two_tower because the checkpoint settings check compares every key there except epochs/patience.
- Toy tests: the full search runs, finished runs are skipped on a re-run, the main/mf/ablation files stay unchanged, final.yaml reads back as numbers and the pick's checkpoint loads with it. Real numbers wait for the GPU run (Day 6a cells in notebooks/06_three_windows.ipynb).


## Day 6a results: Two-Tower tuning on validation (Colab GPU)
- 5 new runs. Pick: lr 0.001, weight_decay 1.0, tau 0.05, id_dropout 0.3, best epoch 2 (Day 5a: weight_decay 1e-5, tau 0.07, best epoch 1).
- Recall@100 all / cold / long-tail / warm: tuned 0.0495 / 0.0096 / 0.0022 / 0.0922; Day 5a 0.0478 / 0.0073 / 0.0012 / 0.0910.
- Paired diff vs Day 5a, Recall@100: all +0.0017 [+0.0003, +0.0030]; cold +0.0023 [+0.0002, +0.0045]; long-tail +0.0010 [+0.0002, +0.0019]; warm +0.0012 [-0.0013, +0.0038], not significant.
- Lower learning rates (0.0003, 0.0001) were worse overall. tau 0.1 was no better than Day 5a.
- Limits: small gains, one seed, and selection used the same validation users. Cold is still below ContentKNN (0.0227).

## Day 6b: final Two-Tower copies + candidates (code + toy tests; no real numbers yet)
- Added `scripts/train_windows.py` (always reads configs/final.yaml). T1 is the Day 6a checkpoint, loaded with a settings + epoch check and copied to artifacts/final/. T0 and T2 train exactly fixed_epochs (2) with no early stopping, each on its own window's features. A finished window is skipped only if its settings and epoch count match; a checkpoint with more epochs is retrained, not resumed.
- Checked first: split already had the T0 window (`ranker_A` = labels in [T0, T1), catalog first_ts < T1). Small additions: `prepare_window(cut_name=)`, `TwoTower.score_items`, `ContentKNN.score_items`.
- Candidates T0/T1: top-100, seen items removed, columns user_id/item_id/rank/tt_score/content_cos (float32), no labels, no MF score. T2 candidates are left to Day 8 (`export_candidates` can be reused). T1 Recall@100 must match the 06a table within 0.0001, or the script stops before training T0/T2.
- Toy tests: no seen items or duplicates, ranks without gaps, cold items present, events at/after the cutoff do not change the weights, protected checkpoints unchanged, same seed gives the same candidates. Real numbers wait for the GPU run (Day 6b cells in notebooks/06_three_windows.ipynb).

## Day 6b results: final Two-Tower copies and candidates (Colab GPU)
- T1 is the tuned Day 6a model. Its Recall@100 matches the tuning table exactly (PASS, diff 0). T0 and T2 were trained for 2 fixed epochs with no early stopping.
- Recall@100 all / cold / long-tail / warm: T0 0.0524 / 0.0101 / 0.0018 / 0.0987; T1 0.0495 / 0.0096 / 0.0022 / 0.0922. T2 was trained only (1,014,382 pairs) and not evaluated, because its labels are the test window.
- Candidates (top 100 per user): T0 has 35,945 users and 3,594,500 rows; T1 has 43,584 users and 4,358,400 rows. No user was left without candidates.
- Users with at least one correct item in their top 100: T0 2,839 (7.9%), T1 3,371 (7.7%). Only these T0 users can teach the ranker anything.
- Cold correct items in the candidates: 57 (T0) and 78 (T1). This is very few, so the ranker is unlikely to learn much about cold items.
- Problem: the best T1 checkpoint was missing on Drive after Day 6a, probably because the upload had not finished. It was rebuilt from the best weights saved in the _last.pt file. Every notebook now ends with a Drive flush.
- Plan change: MF+BPR was not tuned on Day 6, although the Day 4 note said it would be. Report it as untuned.

## Day 7a: ranker feature builder (code + toy tests; no real numbers yet)
- `build_ranker_table` in ranking/features.py: 13 float32 features (`FEATURE_COLS`, reused by 07b) + optional `y`. Events with ts >= as_of are dropped on its first line; a cold item shows only is_cold (age is NaN). Times are unix seconds, not ms.
- Checked: categories.npz `top` = level 0 (almost always "Sports & Outdoors") and ids change per window, so the builder makes its own ids from category names. Sample: 2,641/2,675 meta items start with the root, 32 empty, 2 paths lack the root (handled: root stripped, then first name). 20 level-2 names.
- Surprise: 40 of 646 leaf names sit under several parents (e.g. "Gloves" x7), so cat_share matches the full leaf path, not the bare name. Items without metadata or with empty text get NaN cosines.
- Scale check (synthetic, 4.4M rows, 128-d content): ~75 s, ~2.8 GB peak extra memory on a laptop CPU. 07b should print the root/level-2 counts on the full data.
## Day 7b: XGBoost ranker (code + toy tests; no real numbers yet)
- Implemented `train_ranker` / `rerank_candidates` / `feature_importance` (ranking/xgb_ranker.py) and `scripts/run_ranker.py`: train on T0 candidates (features as of T0, labels [T0, T1)), 10% seeded user hold-out for early stopping, then stage A (Two-Tower order) vs stage B (ranker order) on all validation users with the shared evaluate() and paired CIs. Settings fixed in configs/final.yaml `ranker.params` (depth 4, lr 0.05, 500 trees, subsample/colsample 0.8).
- Checked against xgboost 3.2.0: qid must be a sorted integer (users get codes in sorted user_id order); early stopping/metric are constructor args; importance uses `total_gain` (the 80% rule), not xgboost's default average gain.
- Users without T1 candidates are padded with -1 so all 43,584 are scored, as on Day 6a. Hold-out NDCG@10 is measured inside the 100 candidates only, so it is not comparable to full-catalog numbers.
- Safety stops: T0 kept-user count must be 2,839 of 35,945; feature table check (any feature 100% missing or no cold row stops); stage A must match val_tuning.csv within 1e-4; A and B must hold the same items. Real numbers wait for the Colab CPU run (notebooks/07_ranker.ipynb).

## Day 7b results: XGBoost ranker on validation (Colab CPU)
- Trained on 2,839 of 35,945 T0 users (the ones with a correct item in their top 100): 2,555 for training, 284 held out for early stopping. Best iteration 49 (50 trees). All sanity checks PASS.
- NDCG@10 Two-Tower order -> ranker: all 0.0064 -> 0.0073; cold 0.0001 -> 0.0026; long-tail 0.0000 -> 0.0000; warm 0.0119 -> 0.0128.
- Paired diff, NDCG@10: all +0.0008 [+0.0005, +0.0012]; cold +0.0025 [+0.0017, +0.0034]; warm +0.0009 [+0.0003, +0.0016]. Long-tail and no-positive-history: no clear change.
- Recall@10 all 0.0108 -> 0.0123 (+0.0016 [+0.0008, +0.0023]). Recall@100 is unchanged by construction. Criterion 4 holds on validation.
- Top-10: diversity 0.543 -> 0.562, cold share 0.0006 -> 0.0156, coverage 0.022 -> 0.029.
- Top features by total gain: rank 20%, item_pos_30d 14%, item_age_days 12%, tt_score 10%.
- Limit: a cold item is in the catalog only if it got a review during the scoring window. The ranker may partly learn "new item = likely positive", so the cold gain may be smaller in a real shop. One seed only.

## Day 8a: MMR re-ranker + rules (code + toy tests; no real numbers yet)
- Implemented `mmr` (one user, readable reference), `mmr_batch` (float32, chunks of users), `full_order` and `apply_rules` (category cap + cold floor) in rerank/mmr.py, and `scripts/run_rerank.py`: stages A / B / C (lam 0.7, 0.85, 1.0) / D on all validation users with the shared evaluate(), paired CIs (C-B, D-C, D-B) and a paired CI for the per-user diversity change.
- Every stage keeps all 100 candidates (new top 10, then the rest in ranker order), so Recall@100 cannot change. Ties go to the better ranker position; lam=1.0 gives the ranker order exactly. Batch and one-user MMR match exactly on toy data; on the real run up to 2 of 200 sampled users may differ (float rounding on near-ties) before the script stops.
- Lambda and use_rules follow the rule fixed in the prompt (NDCG@10 >= 98% of stage B, diversity CI above 0); the script prints the final.yaml block and does not write it. Added `rerank.use_rules: true` to default.yaml.
- Checked: categories.npz leaf ids are bare leaf names from the T1 vocabulary, so "Gloves" under several parents counts as one category for the cap, and a cold item with a leaf name new at T1 gets id 0 (never capped). Real numbers wait for the Colab run (notebooks/08a_rerank_val.ipynb).

## Day 8a results: MMR and rules on validation (Colab CPU)
- Lambda rule fixed in advance: NDCG@10 at least 98% of the ranker's, diversity change CI above 0, then highest diversity. All sanity checks PASS.
- lambda 0.7: NDCG@10 0.0068 (93.8% of B), diversity 0.697, does not qualify. lambda 0.85: NDCG@10 0.0071 (98.2% of B), diversity 0.628, chosen.
- C (0.85) minus B: NDCG@10 all -0.0001 [-0.0003, +0.0000]; diversity +0.0658 [+0.0653, +0.0664]. Criterion 5 holds on validation, but only narrowly.
- Rules (max 3 per category + cold floor): NDCG@10 0.0069 (95.4% of B), so use_rules = false.
- Surprise: the rules raised cold share in the top 10 (0.0139 -> 0.0240) but lowered cold NDCG@10 (0.0025 -> 0.0014; diff -0.0011 [-0.0016, -0.0006]). Showing more cold items is not the same as showing the right ones.
- 6,060 users got a cold item swapped in; 2,469 swaps were blocked by the cap; 529 lists had to be filled past the cap.

## Day 8b: final test script (code + toy tests; no real numbers yet)
- Added `scripts/final_test.py`: one pipeline for --rehearse (validation, must reproduce the known numbers, then writes rehearsal_ok.json), --prepare (builds and freezes every test list, prints counts only, writes a manifest of hashes) and --score (scores the frozen lists once with evaluate(); a repeat needs --i-know-this-is-the-test and writes _rerun files). MF+BPR is retrained for exactly final.mf_fixed_epochs (5) with no early stopping and can be resumed. The Two-Tower T1/T2 checkpoints are only loaded.
- Every saved piece is reused only if its fingerprint matches (git commit + final.yaml + settings + input files). --rehearse/--prepare refuse if src/, scripts/ or configs/ have uncommitted changes, and --prepare refuses after the test has been scored.
- Checked: a user whose only earlier likes are on items without metadata is still an evaluation user, but has no Two-Tower/MF/ContentKNN history, so they get a row of -1 (no fallback list). Small default-preserving parameters were added to run_ranker.py (label window, as-of time, criterion-4 wording) so the ranker code is reused, not copied.
- Toy tests (CPU): full flow, every refusal, no metric names or decimals in the --prepare output, events at/after T2 change no test model or list, protected files byte-identical, MF resume gives identical weights, PASS/FAIL of each criterion. Real numbers wait for notebooks/08_final_test.ipynb on Colab.

## Day 8b: TEST results (scored once, 2026-12-22 UTC)
- Lists prepared and scored at commit 3fbfd068f215. Rehearsal on validation reproduced all known numbers. Users: all 10,174, cold 1,625, long-tail 3,719, warm 6,186.
- Recall@100 all / cold / long-tail / warm: Popularity 0.0204 / 0.0000 / 0.0000 / 0.0379; ContentKNN 0.0185 / 0.0294 / 0.0225 / 0.0136; MFBPR 0.0163 / 0.0000 / 0.0016 / 0.0302; TwoTower 0.0546 / 0.0094 / 0.0036 / 0.1021.
- NDCG@10 all: A Two-Tower 0.0066, B ranker 0.0082, C MMR 0.0082 (final system), D rules 0.0080.
- B minus A, NDCG@10: all +0.0016 [+0.0005, +0.0025]; cold +0.0052 [+0.0024, +0.0085]; warm +0.0012 [-0.0004, +0.0028], not significant.
- C minus B: NDCG@10 -0.0000 [-0.0003, +0.0003]; diversity +0.0542 [+0.0531, +0.0553].
- Criterion 1 FAIL: Two-Tower minus ContentKNN on cold Recall@100 is -0.0200 [-0.0276, -0.0129]. Criteria 2, 4 and 5 PASS. Criterion 3 (latency) is checked on Day 9.
- Limits: one seed; MF+BPR was never tuned; the ranker's cold gain comes from about 10 users, and cold items are in the catalog only if they got a review in the test period.
- Problem: two model files on Drive were empty or missing before the test. They were restored from their _last.pt copies (weights checked as identical) before any test score was seen.
- Nothing is tuned after this point.

## Day 9a: serving export, FAISS index, live pipeline (code + toy tests; no real numbers yet)
- Added `scripts/export_serving.py` (Colab: writes only artifacts/serving/ + serving_bundle.zip, prints counts only), `serve/index.py` (exact IndexFlatIP), `serve/pipeline.py` (`Pipeline(serving_dir).recommend(user_id, k)`: FAISS top 100 unseen -> 13 features by numpy lookups -> XGBoost -> `mmr_batch`; no torch) and `scripts/check_serving.py` (200 parity users, PASS at >= 198 exact top-10 matches). Notebook: notebooks/09_export_serving.ipynb.
- Checked: a plain xgboost Booster uses ALL saved trees (best + up to 30 extra); `XGBRanker.predict` uses the best iteration, so serving passes `iteration_range=(0, best+1)` (test shows the trap is real). The FAISS index holds the eligible test catalog only (must be 300,656 items, else STOP). The ranker's cat_share uses full-path leaf codes, while the rules use the bare categories.npz leaf ids. tt_score/rank/content_cos come from the candidate export, not from build_ranker_table.
- Item and user feature columns are made by build_ranker_table itself during the export. On the Day 8b toy world the real export reproduced 34 of 34 frozen stage C lists exactly, the live features matched (largest diff 1.2e-7) and artifacts/test/ + artifacts/final/ stayed byte-identical.
- Real export, parity count and bundle size wait for the Colab run (GPU runtime, as on Day 8).

## Day 9b: FastAPI demo (no training, tuning or scoring; artifacts/ unchanged)
- `serve/api.py`: the Pipeline is loaded once at startup (lifespan; folder from NOVAREC_SERVING_DIR, default artifacts/serving). Endpoints: /health, /info, /demo_users, /history, /recommend, /similar, all with pydantic response models. A missing folder gives 503 with a how-to message; /health and /info (loaded=false) still answer. No torch.
- On the real files: 300,656 catalog items, 231,059 known users, T2 = 2023-04-02 00:08:43 UTC (T2 is stored as Unix seconds). /recommend gave exactly the frozen top 10 for 20 of 20 parity users; one request takes about 13 ms (retrieval 5.5, rank 6.5, rerank 1.1).
- Surprise: the only "liked before T2" list in the bundle (the ContentKNN history) is in data order, not time order, so /history says so. Missing titles are stored as "" (15 items) and missing categories as "" (12,366 items); the API returns null for both.
- /similar = cosine of item-tower vectors (they have length 1) over the catalog, with the item itself removed. It is model similarity, not text similarity.

## Day 9c: latency benchmark (local CPU, 2026-12-22 18:26 UTC)
- 1000 random known users (seed 42), k = 10, one request at a time, 50 warm-up requests not counted; 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, 11.7 GB RAM, Windows 11 CoreSingleLanguage (build 10.0.26300), catalog 300,656 items, default threads.
- Pipeline p50 / p95 ms: retrieval 2.5 / 3.1, rank 1.1 / 1.4, rerank 0.5 / 0.6, total 4.1 / 5.5.
- API over HTTP (client time): p50 7.5, p95 9.5, p99 10.4, max 68.2 ms; HTTP + JSON overhead p50 3.2 ms. **Criterion 3 PASS** (p95 < 50 ms). Slowest part by p95: overhead.
- Surprises: the HTTP layer (FastAPI + JSON + access log) costs almost as much as the whole model pipeline. One request had a 64 ms retrieval spike (kept, it sets the max). Day 9b's "about 13 ms" was a single early request; warmed up, the pipeline takes about 4 ms. The bundle was made with xgboost 3.4.1, the laptop has 3.2.0. Not a load test: one user at a time, local machine, no network delay.

## Day 10: final README and clean-up (no training, tuning or scoring)
- Rewrote README.md with the test results, limitations and next steps. Every result number was checked against its file in reports/ or these notes.
- Fixed outdated facts in docs/00, 01, 02 and 07 (catalog size, rules switched off, artifact names, demo files) and ticked all days in docs/06. Sections 6 and 9 of docs/01 are unchanged, because they were fixed before the test.
- The average of 4.4 liked items per user covers the whole 3-year dataset. The final Two-Tower trained on 1,014,382 likes from 231,059 users (also about 4.4 each); the validation model had 910,732 from 222,986 (about 4.1).
- Surprise: test_criteria.csv still says criterion 3 is "checked on Day 9"; its PASS is in latency.csv.
- Clean-up: removed the TODO cell in notebook 02, the "skip if not implemented" test hook (tests/conftest.py) and .env.example (no code read it). Kept `save`/`load` in serve/index.py, because tests/test_serving.py uses them, and `paths.processed`, so the config stays as it was for the results.
- docs/04 checklist: 5 of 8 items ticked. Not proven by these notes or a test: the exact count of items wrongly called cold, item counts per slice and window, and the "no future counts" rule for item filters.

## Day 10: METHODS.md (documentation only; no training, tuning or scoring)
- Added METHODS.md (one section per method, formulas taken from the code) and a link in README.md. The NDCG and MMR examples use made-up numbers, computed with `ndcg_at_k` and `mmr`.
- Fixed docs/02: the BPR loss has no penalty term; weight decay is a separate AdamW step.
- Surprise: the final test ranker uses only 17 trees (best iteration 16, 47 built; from artifacts/serving/ranker_meta.json). The validation ranker used 50.
