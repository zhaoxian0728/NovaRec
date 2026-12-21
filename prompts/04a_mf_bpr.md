# MF + BPR baseline

- **Day:** Day 4
- **Where it runs:** WRITE locally with a tiny run; TRAIN on COLAB/KAGGLE GPU
- **Needs GPU:** YES (GPU recommended)
- **Claude should read first:** docs/02_architecture.md, src/novarec/models/mf_bpr.py, notebooks/04_mf_bpr.ipynb
- **Done when:** mf.pt + validation row for MF+BPR.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `MFBPR` in PyTorch: user/item embeddings (64-d), BPR loss `-log sigmoid(s(u,i+) - s(u,i-)) + weight decay`, one uniformly sampled negative per positive (resample if it hits a known positive when cheap), AdamW, mini-batches, early stopping on validation Recall@100 (computed with the shared evaluate()), checkpoint every epoch to artifacts/ and support `--resume`.
Cold items have no trained vector: make `recommend()` score them with a fixed neutral value so they rank below trained items (document this) and report that this is expected.
Fill notebooks/04_mf_bpr.ipynb to run on Colab/Kaggle and save mf.pt + results to Drive. Locally just run 2 epochs on the dev_small config to prove it works. Add a test that loss decreases on a toy dataset.
End by telling me how to run the notebook and what numbers I should paste back.
