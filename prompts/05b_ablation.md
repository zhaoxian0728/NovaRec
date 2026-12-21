# Ablation: ID-only vs content-only vs hybrid (and logQ on/off if time)

- **Day:** Day 5
- **Where it runs:** COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** notebooks/05_two_tower.ipynb, plan section 4.4-4.5
- **Done when:** Ablation table + figure.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Write `scripts/run_ablation.py` (and fill the notebook cells) that trains with identical settings: (1) ID-only, (2) content-only, (3) hybrid with ID dropout p=0.3, (4) hybrid p=0.5, and, only if time, (5) hybrid without logQ. Evaluate each on VALIDATION with shared evaluate(): Recall@100 and NDCG@10 for all/cold/long-tail/warm with CIs. Save results/val_ablation.csv and a bar chart to reports/figures/.
End with a 5-line plain-English reading of what the numbers say (which component helps cold items, which helps warm). Remember cutting order: logQ ablation and ID-only/content-only are the LAST things to cut.
