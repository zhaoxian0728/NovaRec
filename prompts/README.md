# Prompts: paste into Claude Code, in order

Each file has a header (day, where it runs, GPU?) and the prompt below the `---` line. Copy **everything below the `---`** into Claude Code in VS Code (it already reads `CLAUDE.md`).

**Where:** `LOCAL` = run in VS Code on your computer (CPU). `COLAB/KAGGLE` = commit + push, then run the matching notebook there. `GPU` = needs a GPU runtime.

| # | Day | Prompt | Where it runs | GPU? |
|---|---|---|---|---|
| 00 | Day 0 | [Project setup and sanity check](00_setup.md) | LOCAL (VS Code) | No |
| 01a | Day 1 | [Download / stream raw data (sample first)](01a_download.md) | LOCAL for the sample; full file on COLAB/KAGGLE (CPU is fine, needs internet) | No |
| 01b | Day 1 | [ETL: stream JSONL to filtered Parquet](01b_etl.md) | LOCAL on the sample (develop + test); then COLAB/KAGGLE CPU for the full run | No |
| 01c | Day 1 | [EDA notebook: counts, sparsity, cold-target counts](01c_eda.md) | LOCAL on the sample; COLAB/KAGGLE for the full data | No |
| 02a | Day 2 | [Leakage-safe chronological split](02a_split.md) | LOCAL (small) / COLAB CPU (full) | No |
| 02b | Day 2 | [Content features: TF-IDF to 128-d SVD](02b_features.md) | LOCAL (small) / COLAB CPU high-RAM (full) | No |
| 02c | Day 2 | [Popularity baseline + shared recommend interface](02c_popularity.md) | LOCAL | No |
| 03a | Day 3 | [Evaluation metrics + unit tests FIRST](03a_metrics.md) | LOCAL | No |
| 03b | Day 3 | [Slices, paired bootstrap, diversity, one evaluate() function](03b_eval_harness.md) | LOCAL | No |
| 03c | Day 3 | [Content-kNN baseline and first full results table](03c_content_knn.md) | LOCAL (small) / COLAB CPU (full) | No |
| 04a | Day 4 | [MF + BPR baseline](04a_mf_bpr.md) | WRITE locally with a tiny run; TRAIN on COLAB/KAGGLE GPU | YES (GPU recommended) |
| 05a | Day 5 | [Hybrid Two-Tower with logQ and ID dropout](05a_two_tower.md) | WRITE locally with a tiny run; TRAIN on COLAB/KAGGLE GPU | YES |
| 05b | Day 5 | [Ablation: ID-only vs content-only vs hybrid (and logQ on/off if time)](05b_ablation.md) | COLAB/KAGGLE GPU | YES |
| 06a | Day 6 | [Small tuning on validation](06a_tuning.md) | COLAB/KAGGLE GPU | YES |
| 06b | Day 6 | [Train three Two-Tower copies and export top-100 candidates](06b_three_windows.md) | COLAB/KAGGLE GPU | YES |
| 07a | Day 7 | [Ranker feature builder with leakage unit test](07a_ranker_features.md) | LOCAL (small) / COLAB CPU high-RAM (full) | No |
| 07b | Day 7 | [Train the XGBoost ranker; score on validation](07b_ranker_train.md) | COLAB CPU high-RAM (or local if the table is small); GPU optional | No (optional) |
| 08a | Day 8 | [MMR re-ranker and optional rules](08a_rerank.md) | LOCAL | No |
| 08b | Day 8 | [Refit and final TEST numbers (once)](08b_final_test.md) | COLAB/KAGGLE (GPU already trained; ranker on CPU) | Mostly no |
| 09a | Day 9 | [FAISS exact index and the three-stage pipeline](09a_faiss.md) | LOCAL (CPU) | No |
| 09b | Day 9 | [FastAPI demo](09b_api.md) | LOCAL (CPU) | No |
| 09c | Day 9 | [Latency benchmark per stage](09c_latency.md) | LOCAL (CPU only: this is the point) | No |
| 10a | Day 10 | [Final README with results, CIs and limitations](10a_readme.md) | LOCAL | No |
| S1 | After Day 10 | [STRETCH: pretrained sentence encoder instead of TF-IDF+SVD](S1_sentence_encoder.md) | COLAB/KAGGLE GPU | YES |
| S2 | After Day 10 | [STRETCH: add a new item without retraining](S2_new_item_demo.md) | LOCAL (CPU) | No |
| S3 | After Day 10 | [STRETCH: LightGBM ranker vs XGBoost](S3_lightgbm.md) | COLAB CPU or LOCAL | No |

**Tip:** if Claude Code proposes something outside the prompt (extra models, big refactors), say "stay within this task".
