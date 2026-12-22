# Ablation: ID-only vs content-only vs hybrid (and logQ on/off)

- **Day:** Day 5
- **Where it runs:** WRITE + toy tests LOCAL; RUN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** CLAUDE.md, src/novarec/models/two_tower.py, scripts/run_two_tower.py, scripts/run_mf_bpr.py, scripts/run_baselines.py, notebooks/05_two_tower.ipynb
- **Done when:** Ablation table (CSV) + figure.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Write `scripts/run_ablation.py` (and add the notebook cells) that trains the Two-Tower with IDENTICAL settings except the one thing each variant changes. An ablation means removing or changing one component at a time to see what it contributes.

VARIANTS (validation window, C = T1)
1. id_only: use_content = false, use_id = true.
2. content_only: use_id = false, use_content = true.
3. hybrid_p03: both on, id_dropout 0.3, logq on. Reuse the already trained artifacts/two_tower_T1.pt through from_checkpoint instead of retraining; do not overwrite it.
4. hybrid_p05: both on, id_dropout 0.5, logq on.
5. hybrid_nologq: both on, id_dropout 0.3, logq off.
Same seed, same early stopping (fixed seeded subset of about 10,000 validation users, patience from config), same all other settings from configs/default.yaml.

IMPORTANT
- Each variant writes to its OWN folder, artifacts/ablation/{variant}/, with its own checkpoints. Never overwrite artifacts/two_tower_T1.pt or artifacts/mf.pt.
- Support --resume and skip variants that are already finished (their best checkpoint exists and is complete), so a Colab disconnect only repeats the interrupted variant. Add a --variants option to run a subset.
- VALIDATION ONLY. Never run the test window; no flag for it.

EVALUATION
- Score each variant with the shared evaluate() on the full validation window, reusing the helpers from the earlier scripts (do not copy logic).
- Print one table: variant x slice (all / cold / long-tail / warm / no-positive-history) with n_users, Recall@100, Recall@10, NDCG@10 and 95% CIs, plus best epoch for each variant.
- Print paired differences (variant minus hybrid_p03) per slice for Recall@100 and NDCG@10 using compare().
- Save the table to reports/val_ablation.csv (the folder reports/ exists; there is no results/ folder).
- Draw a grouped bar chart of Recall@100 per slice, one bar per variant, with error bars from the CIs, save to reports/figures/val_ablation.png. Colorblind-safe colours, labelled axes, readable on a white background.
- Do NOT write an interpretation of the numbers; I will read the real numbers myself.

TESTS (toy data, CPU)
- The script runs all five variants for 1-2 epochs on toy data and writes the CSV and the PNG.
- Variants do not overwrite each other's or the main checkpoints.
- A finished variant is skipped on re-run.
- Validation only (no test-window output).

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run it in the notebook and which numbers to paste back.