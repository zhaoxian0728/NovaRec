# Latency benchmark per stage

- **Day:** Day 9
- **Where it runs:** LOCAL (CPU only: this is the point)
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, docs/01 section 6 (criterion 3), docs/05, src/novarec/serve/pipeline.py, api.py, scripts/check_serving.py, scripts/demo_requests.py
- **Done when:** reports/latency.csv and a PASS or FAIL for criterion 3.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to this. Only measure: do not change the pipeline, the API or any file in artifacts/, and do not optimise anything. Before coding, check every assumption below against the real code and tell me what does not match.

Write scripts/benchmark_latency.py. It measures two things, with the same 1,000 random known users (seed from the config, drawn from all users in the serving folder, not only the parity users), k = 10, one request at a time:
1. PIPELINE: Pipeline.recommend called directly. Report retrieval, rank (features + XGBoost), rerank and total, from the existing timings.
2. API: the same requests over HTTP to a real uvicorn server on 127.0.0.1. The script starts the server itself on a free port, waits until /info says loaded, reuses one connection, and always stops the server at the end, also after an error. Measure the full time seen by the client.
Rules:
- 50 warm-up requests first, with other users, not counted. Report the number of warm-up requests.
- Use time.perf_counter. Do not remove slow requests or outliers.
- Leave the thread settings at their defaults and print them, together with the CPU model, number of cores, RAM, Windows and Python versions, the faiss and xgboost versions, the catalog size and the date.
- Report mean, p50, p95, p99 and max in ms for every row.
- Criterion 3 in docs/01: p95 API latency below 50 ms on CPU, all three stages. The verdict uses the p95 of the HTTP measurement. Print PASS or FAIL with the number.
- If it fails, show which stage takes the most time and suggest the cheapest fix, but do not implement it.
- Print one honest sentence: this is one user at a time on a local machine, without network delay, so it is not a load test.

OUTPUTS
- reports/latency.csv (one row per measurement and stage, with the machine details)
- reports/figures/latency.png (p50 and p95 per stage and for the API, with the 50 ms line)
- a short block that I can paste into reports/notes.md

TESTS (toy serving folder from the existing helpers)
- The percentile summary is correct on known numbers.
- The script runs end to end with a few requests and writes the CSV and the figure.
- The verdict function gives PASS and FAIL correctly, and exactly 50 ms is a FAIL.
- The server process is stopped after a normal run and after an error.

FINISH
Run pytest and ruff check src tests scripts. Then run the real benchmark once on this laptop, and show me the full output. Append the results to reports/notes.md. Do not commit. Tell me what did not match this prompt.