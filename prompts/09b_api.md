# FastAPI demo

- **Day:** Day 9
- **Where it runs:** LOCAL (CPU)
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md (Serving), src/novarec/serve/api.py, pipeline.py, index.py, scripts/export_serving.py, tests/test_api.py, tests/test_serving.py
- **Done when:** the API runs on my Windows laptop and all endpoints are tested.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to APIs. The test is finished: do not train, tune or score anything, and do not change the files in artifacts/. No frontend, database or login. Before coding, check every assumption below against the real code and tell me what does not match.

IMPLEMENT src/novarec/serve/api.py
- Load Pipeline once at startup with FastAPI's lifespan. The folder comes from the environment variable NOVAREC_SERVING_DIR, default artifacts/serving.
- If the folder is missing, the app still starts. /health works, and the other endpoints return 503 with a message that says how to get the files.
- Do not import torch anywhere in the serving code.

ENDPOINTS (all GET, with pydantic response models and short plain descriptions, because I will demo from the /docs page)
1. /health: keep {"status": "ok"} exactly, because an existing test checks it.
2. /info: catalog size, number of users, the T2 date, mmr_lambda, use_rules, and whether the files are loaded.
3. /demo_users?n=5: a few user ids to try, taken from the parity users in the serving folder. n from 1 to 50.
4. /history?user_id=&limit=10: titles and categories of items this user liked before T2, from the data already in the serving folder. Say in the description if they are not in time order. limit from 1 to 50.
5. /recommend?user_id=&k=10: item id, title, category, is_cold, tt_score, ranker_score, position, and timings in ms. k from 1 to 50.
6. /similar?item_id=&k=10: nearest catalog items by item tower vector, without the item itself. Say in the description that these scores are model similarity, not text similarity.
Errors: unknown user or item gives 404 with a clear message; a bad k, n or limit gives 422. Missing titles must not crash the response.
NaN and numpy types must be converted so that the JSON is always valid.
Add code to pipeline.py only where an endpoint needs it. recommend() must keep giving exactly the same results.

SCRIPT: scripts/demo_requests.py
Calls a running API: /health, /info, one demo user, their history, their recommendations, and items similar to the first recommendation. Prints it all in a readable way. Gives a clear message if the API is not running.

README
Add a short "Run the demo" section only: get the serving files, start the server with
.venv\Scripts\python.exe -m uvicorn novarec.serve.api:app
then open http://127.0.0.1:8000/docs. Do not change the rest of the README; that is Day 10. Do not use --reload in the demo command, because it loads the files twice.

TESTS (toy serving folder from the existing test helpers, FastAPI TestClient)
- Every endpoint: normal case, unknown id, and out-of-range numbers.
- /recommend returns the same items in the same order as Pipeline.recommend.
- /similar never returns the item itself.
- With a missing folder: /health is 200 and the others are 503.
- An item with a missing title or category gives valid JSON.
- The existing test_health still passes unchanged.
- The API module does not import torch (fresh Python process).

FINISH
Run pytest and ruff check src tests scripts. Append 3-5 lines to reports/notes.md. Do not commit. Tell me what did not match this prompt, and give me exact Windows steps to start the API, try it in the browser and stop it.