# Leakage-safe chronological split

- **Day:** Day 2
- **Where it runs:** LOCAL (small) / COLAB CPU (full)
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md, src/novarec/data/split.py, tests/test_split_leakage.py
- **Done when:** cutoffs.json, windows, slice labels, passing leakage tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. Read docs/04_data_and_split_spec.md and configs/default.yaml (split.*) first.

Implement `novarec.data.split`.

WHERE IT RUNS
Write the code and toy-data tests locally. The full data (data/interim/interactions.parquet, items.parquet) lives on my Google Drive, so do NOT stop when it is missing here. Add a small script or notebook cell I can run on Colab (CPU) that builds the windows and writes artifacts/cutoffs.json there.

REUSE, DON'T DUPLICATE
Do not re-implement cutoffs or slices. Move or import `compute_cutoffs` and `classify_items` from src/novarec/data/eda.py into split.py (or have eda.py import them from split.py), so there is exactly one copy of the logic. Keep the existing eda tests passing.

CUTOFFS
- `compute_cutoffs`: use the CALENDAR span. Window start = midnight UTC of the first day of the kept window; end = latest timestamp; span = end - start.
  T2 = end - split.test_frac_time * span (test = t >= T2).
  T1 = T2 - split.val_frac_time * span (validation = [T1, T2)).
  T0 = T1 - split.ranker_frac_time * (T1 - window start).
  All fractions come from split.* in the config. No hard-coded dates.
- Save to artifacts/cutoffs.json: T0, T1, T2, window_start, window_end and the fractions used.

WINDOWS (`make_windows`)
- train = t < T1; val = [T1, T2); test = t >= T2.
- Ranker views, as in the "Ranker windows" table in docs/04:
  for validation: retriever-train t < T0, labels [T0, T1);
  for test: retriever-train t < T1, labels [T1, T2).
- Validation trains on t < T1. The final test refits on train+val (cutoff T2). T0 and T1 are the ranker label windows.

SLICES (`item_slices`)
- It needs the items table, not just train. Signature must take items (with first_ts) as an argument.
- For a given cutoff C (it must work for every cutoff, because slices are relative to the retriever's training cutoff):
  cold = GLOBAL first_ts >= C (never "0 interactions in the windowed data");
  longtail = 1 to 5 positives before C;
  warm = more than 5 positives before C;
  no_positive_history = first_ts < C but 0 positives before C (count it separately).

USERS, TARGETS, HISTORY, CATALOG
- Evaluated users need at least 1 POSITIVE before the relevant cutoff. Only targets with has_meta=True count.
- A user's input history = their positives before that cutoff, and never any event at or after it.
- "Already seen" items to remove at ranking time = ANY interaction before the cutoff, including low ratings.
- Eligible catalog: validation = items with has_meta=True and first_ts before T2. Test = items with has_meta=True and first_ts before the end of the data. Use global first_ts, not the windowed table.

TESTS (toy data, no real files needed)
- cutoffs are ordered T0 < T1 < T2, and T0 matches the calendar formula.
- no event in train has ts >= its cutoff.
- cold items (first_ts >= cutoff) have no events before the cutoff.
- slice thresholds: exactly 5 positives -> longtail, 6 -> warm.
- the no_positive_history bucket works.
- a prior low-rating event does not count as history, but does count as "seen".
- history never includes future events.
- Make tests/test_split_leakage.py meaningful (it currently only checks cutoff order).

REPORT (printed when run on Colab)
- Sizes of each window.
- Cold / longtail / warm / no_positive_history target counts per window.
- Users with at least 1 cold target. Under about 1,000 = unstable; say so clearly.
- Consistency check: with the config fractions (0.15 / 0.10 / 0.10), the per-window user and target counts must match eda.py's preview for the same fractions. Print PASS or FAIL.
- Append 3 to 5 lines to reports/notes.md.

Do only this task. Keep diffs small. Run pytest and ruff before saying done.