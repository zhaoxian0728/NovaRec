# Ranker feature builder with leakage unit test

- **Day:** Day 7
- **Where it runs:** LOCAL (small) / COLAB CPU high-RAM (full)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md (Stage 2 table), src/novarec/ranking/features.py, tests/test_ranker_leakage.py
- **Done when:** Leakage-tested feature builder.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `build_ranker_table(candidates, interactions, items, as_of, labels)`. One row per (user, candidate). Features exactly as in docs/02: retrieval (tt_score, rank, content-kNN cosine, MF score NaN for cold); item (log1p train positives, positives in last 30 days, item age in days with NaN if cold, is_cold, top-level category id); user (history length, days since last event, mean log-popularity of history); user x item (share of history in the item's category, cosine of item content with user's last item).
HARD RULE: every statistic reads only events with ts < as_of. Do not use average_rating, rating_number or review text. Missing stays NaN. float32. Vectorise with pandas groupby/merge (no row loops).
Labels (when provided): y=1 if the user has a positive for the item in the label window.
Make tests/test_ranker_leakage.py pass and add: features unchanged when events at/after as_of are altered or deleted; is_cold correct; shapes. Report table size and memory.
