# EDA notebook: counts, sparsity, cold-target counts

- **Day:** Day 1
- **Where it runs:** LOCAL on the sample; COLAB/KAGGLE for the full data
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md (Day-1 checklist), notebooks/01_etl_eda.ipynb
- **Done when:** Figures, printed counts, notes. These numbers decide if the test window is wide enough.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/04_data_and_split_spec.md first (especially the cold-item definition) and configs/default.yaml (split.*).

Fill in `notebooks/01_etl_eda.ipynb` (keep the existing setup cell and the Colab/Drive handling) and create a reusable `src/novarec/data/eda.py` with plain functions the notebook calls. The notebook must read ONLY the full-run outputs in data/interim/ (interactions.parquet, items.parquet), never data/interim/sample/. The full outputs live on my Google Drive, not on this computer, so do NOT stop when they are missing here: write the code and tests locally (tests use tiny hand-made data) and make the notebook fail with a clear message if it finds only sample outputs. I will run the notebook on Colab (CPU).

DEFINITIONS (follow the spec exactly)
- Cold item at a cutoff C: its GLOBAL first_ts (column in items.parquet) is >= C. Never infer cold from the windowed or subsampled interactions.
- Long-tail / warm: count of POSITIVE (label = 1) interactions with ts < C: 1 to 5 = long-tail, more than 5 = warm. An item with first_ts < C but ZERO positives before C goes into a separate bucket "no-positive-history"; count it and tell me how big it is. No users were subsampled (max_interactions was raised), so these counts cover all users with at least 3 positives in the window; say so in the findings.
- Time cutoffs, from the CALENDAR span of the kept window (window start = first day of the window, end = latest timestamp): test = last split.test_frac_time of the span (T2 = end - test_frac * span); validation = the split.val_frac_time before it (T1 = T2 - val_frac * span); T0 = T1 - split.ranker_frac_time * (T1 - window start). Save a preview to artifacts/cutoffs_preview.json (do NOT overwrite artifacts/cutoffs.json).
- Evaluation windows and their training cutoff C:
  1. Validation: C = T1, targets = positives in [T1, T2)
  2. Test: C = T2, targets = positives with ts >= T2
  3. Ranker label window A: C = T0, targets in [T0, T1)
  4. Ranker label window B: C = T1, targets in [T1, T2)
- A target counts only if (a) the target item has has_meta = True (items without metadata are not in the eligible catalog), and (b) the user has at least 1 POSITIVE interaction before C (user history = positives; user cold-start is out of scope). For every window also print how many targets were dropped for no metadata and how many users were dropped for no prior positive.

PRODUCE (short plain-English comments in the code and notebook)
1. Overview: users, items, positives, sparsity; interactions-per-user and per-item histograms (log scale), saved to reports/figures/.
2. Date range and monthly interaction volume (line chart).
3. For EACH of the four windows: the number of valid target positives, and the number of users with at least 1 cold target, at least 1 long-tail target, at least 1 warm target, and at least 1 no-positive-history target. Print a prominent table.
4. Rule of thumb: fewer than about 1,000 users with a cold target in the test window means unstable numbers. If so, say it clearly and print a table of the cold-user count for test_frac_time in {0.05, 0.10, 0.15, 0.20, 0.25} (keeping the other fractions fixed) so I can see what window to choose.
5. Checks that the definition is correct (print PASS / FAIL for each):
   - every cold item has ZERO interactions before its cutoff in interactions.parquet (assert);
   - no item in items.parquet has first_ts_window < first_ts (assert);
   - spot-check table: 10 random cold items and 10 random warm items per cutoff with item_id, title, first_ts and first_ts_window as dates, positive count before the cutoff;
   - INDEPENDENT CHECK: stream data/raw/Sports_and_Outdoors.jsonl once (data/raw/*.jsonl, not the sample) and collect the earliest raw timestamp of the 20 spot-checked item_ids (convert ms to seconds); confirm each equals first_ts. Print PASS/FAIL per item. Say clearly if it can only run on Colab.
6. Plain-words findings written to reports/notes.md.

TESTS: tests/test_eda.py on a tiny hand-made table where you know the answer: cold vs long-tail vs warm vs no-positive-history classification at a cutoff, has_meta filtering of targets, the user needs at least 1 prior POSITIVE (a prior low-rating interaction must not count), the four windows, cutoff computation from the calendar span including T0. Run pytest and ruff.

Do not commit data or large figures. Commit the code when tests pass; do not push.