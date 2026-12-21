# Small tuning on validation

- **Day:** Day 6
- **Where it runs:** COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** configs/default.yaml
- **Done when:** configs/final.yaml with chosen settings.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Add `scripts/tune_two_tower.py`: small grid only (id_dropout in {0.3,0.5}, tau in {0.05,0.07,0.1}; keep everything else fixed), each run with early stopping, evaluated ONLY on validation. Log results to results/val_tuning.csv, pick the best by validation cold Recall@100 subject to warm NDCG@10 within 5% of the best warm number, write the chosen values into configs/final.yaml (do not edit default.yaml). Do not touch the test window. Keep the search small: one p, one tau is acceptable if time is short.
