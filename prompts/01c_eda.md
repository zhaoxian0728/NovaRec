# EDA notebook: counts, sparsity, cold-target counts

- **Day:** Day 1
- **Where it runs:** LOCAL on the sample; COLAB/KAGGLE for the full data
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md (Day-1 checklist), notebooks/01_etl_eda.ipynb
- **Done when:** Figures, printed counts, notes. These numbers decide if the test window is wide enough.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Create `notebooks/01_etl_eda.ipynb` content (keep the setup cell) plus a reusable `src/novarec/data/eda.py` with plain functions the notebook calls.
Produce, with short plain-English comments:
- users / items / positives, sparsity, interactions-per-user and per-item histograms (log scale), saved to reports/figures/.
- the date range and monthly interaction volume.
- a preview of candidate cutoffs: using the 10%/10%/10% time rule (see configs split.*), compute T0,T1,T2 and, for the TEST window, how many users have >=1 **cold** target (cold = item with 0 interactions before the training cutoff T1, i.e. its first event is after T1) and how many have long-tail / warm targets. Print the numbers prominently.
- If too few test users have a cold target for stable numbers (rule of thumb: < ~1,000), say so and suggest a wider test window.
Write the findings into reports/notes.md.
