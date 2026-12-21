# FAISS exact index and the three-stage pipeline

- **Day:** Day 9
- **Where it runs:** LOCAL (CPU)
- **Needs GPU:** No
- **Claude should read first:** docs/02_architecture.md (Serving), src/novarec/serve/index.py, pipeline.py
- **Done when:** Working Pipeline class + tests.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `serve/index.py` (faiss.IndexFlatIP over all item tower vectors including cold items; save/load) and `serve/pipeline.py`: `Pipeline(cfg)` loads artifacts (item vectors, user tower, content matrix, ranker, tables of as-of features, titles) and `recommend(user_id, k)` runs: user tower -> FAISS exact top-(100+m) -> drop seen -> features + XGBoost re-sort -> MMR + rules -> top-k with titles; returns timings per stage in ms. Unknown user -> clean error (user cold-start is out of scope).
Pre-compute item-side and user-side feature tables offline so the request path does no heavy pandas work.
Tests with a tiny fake artifact set (random vectors) so tests run without real data. Also confirm faiss search equals brute-force numpy top-k on random data.
