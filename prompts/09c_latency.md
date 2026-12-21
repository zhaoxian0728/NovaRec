# Latency benchmark per stage

- **Day:** Day 9
- **Where it runs:** LOCAL (CPU only: this is the point)
- **Needs GPU:** No
- **Claude should read first:** plan section 5, criterion 3
- **Done when:** results/latency.csv + verdict on criterion 3.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Write `scripts/benchmark_latency.py`: warm up, then time N=1000 requests with random known users, single-threaded process, report p50/p95/p99 per stage (retrieval / features + ranker / re-rank) and end-to-end. Save results/latency.csv and a bar chart. Print my CPU model and catalog size, and PASS/FAIL against criterion 3 (p95 < 50 ms). If it fails, show where the time goes and propose the cheapest fix (e.g. precomputed features, smaller candidate pool) without implementing it yet.
