# Leakage-safe chronological split

- **Day:** Day 2
- **Where it runs:** LOCAL (small) / COLAB CPU (full)
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md, src/novarec/data/split.py, tests/test_split_leakage.py
- **Done when:** cutoffs.json, windows, slice labels, passing leakage tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `novarec.data.split`.
- `compute_cutoffs`: global time cutoffs T2 (last test_frac_time of the time range), T1 (val_frac_time before it), T0 (last ranker_frac_time of the time before T1). Save to artifacts/cutoffs.json.
- `make_windows`: return train (t<T1), val [T1,T2), test (t>=T2), plus the shifted views for the ranker: retriever-train (t<T0) with labels [T0,T1) for validation, and retriever-train (t<T1) with labels [T1,T2) for test (see the "Ranker windows" table in docs/04).
- `item_slices`: label every item cold (its GLOBAL first_ts from items.parquet is >= the cutoff; never "0 interactions in the windowed data") / longtail (1..5 positives before the cutoff) / warm (>5) / no_positive_history (first_ts < cutoff but 0 positives; count it separately). It needs the items table, not just train. It must work for each cutoff because slices are relative to the retriever's training cutoff.
- Evaluated users must have >=1 POSITIVE before the relevant cutoff, and only targets with has_meta=True count; a user's input history uses only events before that cutoff.
- Eligible catalog at test time = every item with metadata that appears in data through the end of test.
Tests (toy data): cutoffs ordered; no event in train has ts >= cutoff; cold items (first_ts >= cutoff) have no events before the cutoff; slice thresholds correct (5 -> long-tail, 6 -> warm); no-positive-history bucket; a prior low-rating event does not count as history; history never includes future events. Make `tests/test_split_leakage.py` meaningful.
Validation trains on t<T1; the final test refits on train+val (cutoff T2); T0 and T1 are the ranker label windows.
Report: sizes of each window, cold/longtail/warm/no-positive-history target counts per window, users with >=1 cold target (under about 1,000 = unstable; say so).
