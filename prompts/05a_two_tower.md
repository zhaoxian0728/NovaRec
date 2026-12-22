# Hybrid Two-Tower with logQ and ID dropout

- **Day:** Day 5
- **Where it runs:** WRITE + toy tests LOCAL (2-epoch smoke run on dev_small); TRAIN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md (Models and Time windows), docs/05_evaluation_spec.md, src/novarec/models/two_tower.py, src/novarec/models/mf_bpr.py, scripts/run_mf_bpr.py, notebooks/05_two_tower.ipynb
- **Done when:** two_tower.py with tests, scripts/run_two_tower.py, and notebook ready.

After it finishes: run `pytest` and `ruff check src tests scripts`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `TwoTower` in novarec.models.two_tower (PyTorch), same fit/recommend shape as MFBPR so the shared run_window/report helpers work. A two-tower model has one network that turns a user into a vector and one that turns an item into a vector; score = dot product.

WINDOW AND DATA (no leakage)
- The model is fitted for one retriever cutoff C (T0, T1 or T2 from artifacts/cutoffs.json). Validation now uses C = T1. The code must work for any window; checkpoint names are two_tower_{window}.pt. Later we train three copies.
- Train ONLY on positives (rating >= 4) with ts < C, de-duplicated, items mapped with artifacts/features/item_index.json. Content vectors come from artifacts/features/{window}/content.npy. Never use ratings, averages or review text as features.
- HISTORY RULE: for a training pair (u, i+), the user tower's history is only u's positives with ts STRICTLY BEFORE that pair's ts, never i+ itself. Pairs with no earlier history use a zero history vector. At inference the history is all of the user's positives before C. Add a test for this.
- "Untrained item" = no training positive before C (this covers cold items and no-positive-history items).

ARCHITECTURE (settings from configs/default.yaml models.two_tower; nothing hard-coded)
- User tower: user ID embedding + mean content vector of the history items -> 2-layer MLP -> L2-normalise (64-d). Users with no positive before C get no vector (padded -1 in recommend).
- Item tower: item ID embedding (or the shared learned e_UNK) + category embedding + content vector -> 2-layer MLP -> L2-normalise (64-d).
- ID DROPOUT: during training replace each item's ID embedding with e_UNK with probability p (id_dropout, try 0.3 and 0.5). At inference every untrained item uses e_UNK.
- Switches use_id and use_content for the ablation (05b), with identical settings otherwise.

LOSS
- In-batch softmax: logits = z_u @ z_i.T / tau - log(q[item_ids]); cross_entropy(logits, arange(B)). q = item training frequency / total, smoothed and clipped to avoid log 0, computed from the training positives only.
- logq: false gives plain in-batch softmax. Mask duplicate positives of the same item (or same user) in a batch so they are not used as negatives.

TRAINING
- AdamW, mini-batches on GPU if available, seed everything (utils/seed.py), per-epoch seeded shuffling so --resume reproduces uninterrupted training exactly.
- Early stopping on validation Recall@100 with the shared evaluate(), on the same kind of fixed seeded subset of about 10,000 validation users used for MF+BPR. At the end run the full validation evaluation.
- Checkpoint every epoch (two_tower_{window}_last.pt) and the best (two_tower_{window}.pt) to artifacts/; support --resume and refuse a mismatching checkpoint.
- Validation only. Never run the test window.

INFERENCE
- item_embeddings(): vectors for the whole eligible catalog (untrained items via e_UNK), computed in chunks.
- recommend(user_ids, k, seen): exact top-k by dot product over the FULL eligible catalog, seen items (any interaction before C) removed, chunked (never a users x catalog matrix for everyone), -1 padding.

SCRIPT AND NOTEBOOK
- scripts/run_two_tower.py (--config, --interim, --artifacts, --out, --resume, --window default T1): train, then evaluate on validation and print the same table as run_mf_bpr.py for TwoTower with Popularity, ContentKNN and MFBPR (reuse helpers; do not copy logic), paired differences TwoTower minus MFBPR and minus ContentKNN, and beyond-accuracy at 5 decimals. Save reports/val_two_tower.csv. Print the number of untrained items.
- Fill notebooks/05_two_tower.ipynb like notebooks/04_mf_bpr.ipynb (setup, git pull, GPU check, run script, copy results to Drive).

TESTS (toy data, CPU)
- Output shapes; L2 norm of user and item vectors = 1; an untrained item gets a finite vector.
- ID dropout rate is about p in training and 0 at inference.
- Loss decreases on toy data; same seed gives the same result.
- History rule: the target item never contributes to its own pair's history.
- recommend(): no seen items, padding for users without history.
- Resume equals uninterrupted training.
- logq=true and logq=false both run.
- Run 2 epochs locally on configs/dev_small.yaml.

Do only this task. Keep diffs small. Run pytest and ruff before saying done. Append 3 to 5 lines to reports/notes.md. Do not commit.
End by telling me how to run the notebook and which numbers to paste back.