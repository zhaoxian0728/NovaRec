# MF + BPR baseline (collaborative filtering)

- **Day:** Day 4
- **Where it runs:** WRITE + toy tests LOCAL; TRAIN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md, docs/05_evaluation_spec.md, src/novarec/models/base.py, src/novarec/models/mf_bpr.py, src/novarec/models/content_knn.py, scripts/run_baselines.py, notebooks/04_mf_bpr.ipynb
- **Done when:** mf.pt saved and a validation row for MF+BPR next to Popularity and ContentKNN.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `MFBPR` in novarec.models.mf_bpr (PyTorch), following the interface in models/base.py. MF = matrix factorization: each user and each item gets a learned vector, and score = dot product. BPR = a training loss that teaches the model to score items a user liked above items they did not.

TRAINING DATA (no leakage)
- Validation work uses cutoff C = T1 (read from artifacts/cutoffs.json). Train ONLY on POSITIVE interactions (rating >= 4) with ts < C, using split helpers. Nothing at or after C is used for training.
- Index items with the shared artifacts/features/item_index.json. Users: those with at least 1 positive before C.
- Never use ratings, averages or review text as features.

MODEL AND LOSS
- 64-d user and item embeddings. Loss = -log sigmoid(s(u,i+) - s(u,i-)) plus weight decay (AdamW).
- One negative per positive, sampled uniformly from the catalog; resample when it is a known positive of that user, when cheap (a few vectorised retries).
- Mini-batches on GPU when available. All hyper-parameters (dim, lr, weight decay, batch size, max epochs, patience, seed) come from configs/default.yaml, not hard-coded. Seed everything.

EARLY STOPPING
- After each epoch, compute validation Recall@100 with the shared evaluate() on a FIXED random subset of about 10,000 validation users (seeded, same users every epoch) to keep epochs fast. Stop when it has not improved for `patience` epochs; keep the best checkpoint.
- At the end, run the full validation evaluation (all users, same as run_baselines.py).
- Validation only. Never run the test window.

CHECKPOINTS
- Save a checkpoint every epoch to artifacts/ (last) and the best one as artifacts/mf.pt. Support `--resume`.

recommend(user_ids, k, seen)
- Full eligible catalog for the validation window, seen items removed (any interaction before C), top k best first, -1 padding.
- Score users in chunks (chunk x catalog only), never a users x catalog matrix for everyone.
- COLD ITEMS: items with no training positives have no trained vector. Give them one fixed neutral score so they rank below every trained item. Document this in the docstring and print how many catalog items are untrained. Cold recall near 0 is EXPECTED for this model, and not a bug.
- Users with no trained vector (no positives before C): pad with -1, no error.

SCRIPT AND NOTEBOOK
- scripts/run_mf_bpr.py: train (with --resume), then evaluate on the validation window and print the same table style as run_baselines.py for MFBPR together with Popularity and ContentKNN (reuse run_baselines/run_popularity functions; do not copy logic): per slice all / cold / long-tail / warm / no-positive-history with n_users, Recall@100, Recall@10, NDCG@10 and 95% CIs, the paired difference MFBPR minus ContentKNN and MFBPR minus Popularity, and top-10 beyond-accuracy metrics with 5 decimals. Save to reports/val_mf_bpr.csv.
- notebooks/04_mf_bpr.ipynb: Colab/Kaggle GPU. Cells: setup (clone repo, link Drive), `git pull`, check GPU, run `!python scripts/run_mf_bpr.py`, then show where mf.pt and the CSV were saved on Drive.

TESTS (toy data, local)
- Training loss decreases over a few epochs.
- recommend() never returns seen items, ranks untrained (cold) items below trained ones, and pads users with no positives with -1.
- Same seed gives the same result.
- Checkpoint save and resume gives the same weights as uninterrupted training.
- Locally, run 2 epochs on configs/dev_small.yaml to prove the pipeline works.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run the notebook and which numbers to paste back.