# STRETCH: add a new item without retraining

- **Day:** After Day 10
- **Where it runs:** LOCAL (CPU)
- **Needs GPU:** No
- **Claude should read first:** plan stretch (b)
- **Done when:** Live new-item demo.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Add `/add_item` (or a script) that takes a new listing (title, category, description), computes its content vector with the saved vectorizer+SVD, runs the item tower with e_UNK, calls `index.add`, and shows that it can immediately appear in `/recommend` results for a relevant user without retraining. Include a test and a short demo walkthrough in docs/.
