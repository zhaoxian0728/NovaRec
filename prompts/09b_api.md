# FastAPI demo

- **Day:** Day 9
- **Where it runs:** LOCAL (CPU)
- **Needs GPU:** No
- **Claude should read first:** src/novarec/serve/api.py, tests/test_api.py
- **Done when:** Runnable `make api` demo.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `/recommend?user_id=&k=` (returns titles, item ids, is_cold flag, scores, per-stage timings), `/similar?item_id=&k=` (nearest items by item-tower vector; only if time, otherwise leave a 501) and keep `/health`. Load the pipeline once at startup (lifespan). Add pydantic response models, clear 404 for unknown users/items. Add a tiny `scripts/demo_requests.sh` / `.py` with example calls and a README snippet. Tests with the fake artifact set via TestClient.
