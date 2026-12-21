# 06 · 10-Day Schedule

Tick the box when the end-of-day artifact exists. Each day lists its prompt files in `prompts/` and where it runs (**L** = local VS Code, **C** = Colab/Kaggle GPU, **C-cpu** = Colab/Kaggle CPU/high-RAM).

| Day | Milestone (end-of-day artifact) | Prompts | Where |
|---|---|---|---|
| 0 | Repo set up, env works, tests collect | `00_setup` | L |
| 1 | Stream + filter + join → Parquet; timestamp unit confirmed; EDA incl. cold-target counts per window | `01a`, `01b`, `01c` | L (sample) → C-cpu (full) |
| 2 | Cutoffs T0/T1/T2; splits; TF-IDF/SVD features; popularity baseline | `02a`, `02b`, `02c` | L → C-cpu |
| 3 | Eval harness (Recall/NDCG, slices, paired bootstrap, diversity) unit-tested; content-kNN | `03a`, `03b`, `03c` | L |
| 4 | MF+BPR trained and scored | `04a` | C (GPU) |
| 5 | Two-Tower (logQ + ID dropout); ID-only vs content-only vs hybrid ablation | `05a`, `05b` | L (write) + C (GPU) |
| 6 | Small tuning on val; train 3 Two-Tower copies; export top-100 candidates per window | `06a`, `06b` | C (GPU) |
| 7 | Ranker feature builder (leakage test); XGBoost trained on [T0,T1), scored on val | `07a`, `07b` | L + C-cpu |
| 8 | MMR + rules; choose λ on val; refit ranker on [T1,T2); **final test numbers once** | `08a`, `08b` | L + C |
| 9 | FAISS exact; FastAPI `/recommend` (+`/similar`); latency benchmark | `09a`, `09b`, `09c` | L (CPU) |
| 10 | README with results + CIs + limitations; buffer | `10a` | L |
| + | Stretch (only if time) | `S1`, `S2`, `S3` | mixed |

## Daily routine (15 min)
1. Open yesterday's artifact; confirm it exists in Drive/repo.
2. `git pull`, run `pytest`.
3. Paste the day's prompt into Claude Code in VS Code.
4. Review the diff, run tests, commit with a clear message.
5. If it needs a GPU: push → open the Colab notebook → run → save artifacts to Drive.
6. Tick the box below, note surprises in `reports/notes.md`.

## Progress
- [ ] Day 0  - [ ] Day 1  - [ ] Day 2  - [ ] Day 3  - [ ] Day 4
- [ ] Day 5  - [ ] Day 6  - [ ] Day 7  - [ ] Day 8  - [ ] Day 9  - [ ] Day 10

## If you fall behind
Follow the cut order in `01_product_and_project_design.md` §7. Never cut the leakage-safe split, the four retrievers, the ranker, or sliced evaluation with CIs.
