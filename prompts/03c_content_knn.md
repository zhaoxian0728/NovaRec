# Content-kNN baseline and first full results table

- **Day:** Day 3
- **Where it runs:** LOCAL (small) / COLAB CPU (full)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md, src/novarec/models/content_knn.py
- **Done when:** First results table (val) for 2 baselines.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `ContentKNN`: user profile = mean of content vectors of the user's history (events before the retriever's cutoff), L2-normalised; score = cosine to every item in the eligible catalog; remove seen; top-k. Batch the matrix multiply (users in chunks) so RAM stays small.
Then write `scripts/run_baselines.py` that evaluates Popularity and ContentKNN on the VALIDATION window with the Day-3 evaluate() and prints the table (all / cold / long-tail / warm; Recall@100, NDCG@10 with CIs) and saves results/val_baselines.csv.
Sanity expectation to check and report: popularity cold = 0; content-kNN cold > 0.
