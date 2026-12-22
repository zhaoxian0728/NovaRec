# Small tuning on validation

- **Day:** Day 6
- **Where it runs:** WRITE + toy tests LOCAL; RUN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** CLAUDE.md, configs/default.yaml, src/novarec/config.py, src/novarec/models/two_tower.py, src/novarec/models/torch_base.py, scripts/run_ablation.py, scripts/run_two_tower.py, notebooks/06_three_windows.ipynb
- **Done when:** reports/val_tuning.csv and final.yaml with the chosen settings.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

FIRST: check every assumption in this prompt (file names, helpers, checkpoint settings check) against the real code. If something does not match, say so in the plan before writing code.

WHY
On Day 5 the hybrid Two-Tower (id_dropout 0.3, tau 0.07, lr 0.001, weight_decay 1e-5, logQ on) was best at epoch 1 and then got worse while its training loss kept falling: overfitting. content_only did not do this, so the ID embeddings are the likely cause. id_dropout 0.5 was not better than 0.3.

Write `scripts/tune_two_tower.py`.

SEARCH (exactly 5 new trainings, one setting changed at a time)
- Reference: the Day 5a model, artifacts/two_tower_T1.pt. Load it read-only with from_checkpoint; do not retrain it.
- Stage 1, learning rate: 0.0003 and 0.0001.
- Stage 2, weight decay: 1.0, with the stage 1 pick. (AdamW shrinks weights by lr x weight_decay per step, so values like 1e-4 do almost nothing here.)
- Stage 3, temperature: tau 0.05 and 0.1, with the stage 2 pick.
- Everything else stays as in the config: id_dropout 0.3, logq, use_id and use_content on, same sizes, batch size, seed, max epochs and patience. Same early stopping on the same fixed 10,000 validation users.
- If a run reaches the maximum number of epochs without early stopping, print a clear warning.
- Each run has its own folder artifacts/tuning/{run_name}/. Never write to artifacts/two_tower_T1.pt, artifacts/mf.pt or artifacts/ablation/.
- Support --resume and skip finished runs, reusing the helpers in run_ablation.py.
- VALIDATION ONLY (C = T1). Never run the test window; no flag for it.

SELECTION (the same rule after every stage, over all runs so far including the reference)
1. Keep runs whose warm NDCG@10 is at least 95% of the best warm NDCG@10.
2. Among those, take the highest cold Recall@100.
3. Compare that run with the current pick (the reference at the start) using the paired 95% CI. Switch only if the CI is entirely above 0 for cold Recall@100 or for all Recall@100, and is not entirely below 0 for either one. Otherwise keep the current pick.
Keeping the Day 5a settings is a valid result; say so plainly if it happens.

REPORT
- Score every run on the full validation window with the shared evaluate() and the existing report helpers: Recall@100, Recall@10 and NDCG@10 for all / cold / long-tail / warm / no-positive-history, with 95% CIs, and the best epoch.
- Paired differences, each run minus the reference, for Recall@100 and NDCG@10.
- Sanity check: the reference must reproduce Recall@100 all 0.0478, cold 0.0073, long-tail 0.0012, warm 0.0910. If not, stop with an error before training. Toy tests can switch this check off.
- Save reports/val_tuning.csv.
- Print the pick after each stage and the reason in plain words.

OUTPUT: final.yaml
- Write it to artifacts/results/final.yaml (on Drive, so it survives the Colab session) and print its full contents. I will copy it to configs/final.yaml on my laptop and commit it. Do not write into configs/ from Colab and do not edit configs/default.yaml.
- load_config merges an override file on top of default.yaml, so write only these keys:
  models: two_tower: lr, weight_decay, tau, id_dropout
  final: fixed_epochs (best epoch of the pick, counted from 1) and t1_checkpoint (path of the pick's best checkpoint, relative to artifacts/)
- Keep fixed_epochs OUT of models.two_tower: the checkpoint settings check compares those keys and would refuse existing checkpoints.
- Write numbers so YAML reads them back as numbers (1.0e-05, not 1e-5).

NOTEBOOK
In notebooks/06_three_windows.ipynb keep the setup cell and add a "Day 6a tuning" section: git pull, GPU check, free Drive space (about 6 GB needed), `!python scripts/tune_two_tower.py --resume`, then copy the CSV to artifacts/results/.

TESTS (toy data, CPU)
- The full search runs for 1-2 epochs and writes the CSV and final.yaml.
- The selection rule on hand-made scores: the 95% warm rule, a real switch, and keeping the current pick.
- Runs do not overwrite each other or the main checkpoints; finished runs are skipped.
- load_config on the written final.yaml changes only the listed keys, the values are numbers, and the pick's checkpoint still loads with those settings.
- No test-window output.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run it in the notebook and which numbers to paste back.