# STRETCH: LightGBM ranker vs XGBoost

- **Day:** After Day 10
- **Where it runs:** COLAB CPU or LOCAL
- **Needs GPU:** No
- **Claude should read first:** plan stretch (c)
- **Done when:** Comparison table.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Train `LGBMRanker` (lambdarank) on the same feature tables and settings budget, compare to XGBoost on VALIDATION with paired CIs for NDCG@10 overall and cold. Report in a small table; do not change the main pipeline unless LightGBM is clearly better and I approve.
