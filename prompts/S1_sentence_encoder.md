# STRETCH: pretrained sentence encoder instead of TF-IDF+SVD

- **Day:** After Day 10
- **Where it runs:** COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** plan stretch (a)
- **Done when:** Comparison table.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Add an optional `features.encoder: minilm` path using `sentence-transformers/all-MiniLM-L6-v2` (384-d, project to 128 via a fixed random/PCA projection fitted on train items) producing the same content interface. Re-run the Two-Tower with it using identical settings and compare cold Recall@100 vs TF-IDF+SVD on VALIDATION with paired CIs. Do not touch the test window unless I ask.
