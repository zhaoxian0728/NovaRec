# FAISS exact index and the three-stage pipeline

- **Day:** Day 9
- **Where it runs:** code + toy tests LOCAL (CPU); the export of the serving files runs once on COLAB (CPU, High-RAM); serving runs LOCAL
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, docs/02_architecture.md (Serving), configs/final.yaml, src/novarec/serve/, src/novarec/ranking/features.py, src/novarec/rerank/mmr.py, src/novarec/models/two_tower.py, content_knn.py, scripts/final_test.py, scripts/run_ranker.py, reports/notes.md
- **Done when:** toy tests pass, the serving files are exported on Colab, and the live pipeline matches the frozen test lists.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems. The test is finished: do not train, tune or re-score anything, and do not change artifacts/test/, artifacts/final/ or configs/final.yaml. Before coding, check every assumption below against the real code and tell me what does not match.

WHAT IS SERVED
The final system from Day 8, stage C, as of T2: Two-Tower (artifacts/final/two_tower_T2.pt) -> ranker (artifacts/test/ranker.json) -> MMR at rerank.mmr_lambda. Rules run only if rerank.use_rules is true (it is false). All features are as of T2.

PART 1: scripts/export_serving.py (runs on Colab, writes only to artifacts/serving/ and one zip)
Pre-compute everything a request needs, as compact numpy/parquet files:
- item tower vectors for all items in item_index order, cold items included (float32)
- user tower vectors for every user with at least one usable positive before T2, plus the user id list
- the content matrix, the item feature columns, the category ids and full category path ids, and is_cold
- per user: seen items to remove (every event before T2, same rule as the evaluation), the history needed for content_cos, cat_share and last_item_cos, and the user feature columns
- item ids, titles and leaf category names
- the ranker, its feature order and its best iteration
- final settings, T2 and the git commit
- a parity file: 200 seeded test users with their frozen stage C top 10 from artifacts/test/
Print the size of each file and the total. Zip the folder to artifacts/serving_bundle.zip. If the total is above 1 GB, tell me what takes the space.
Stop with a clear error if an input file is missing or has 0 bytes (this happened with Drive before).

PART 2: src/novarec/serve/index.py
build_index (faiss.IndexFlatIP), save, load and search. Exact search, no approximation.

PART 3: src/novarec/serve/pipeline.py
Pipeline(serving_dir) loads the exported files once. recommend(user_id, k=10) does:
1. look up the user vector; an unknown user raises a clear error (user cold-start is out of scope)
2. FAISS search for 100 + number of seen items, drop the seen items, keep the top 100
3. build the 13 features with numpy lookups only (no pandas in a request), in exactly the FEATURE_COLS order
4. score with xgboost, using the best iteration only. Check this: a plain Booster may use all trees unless told otherwise, unlike XGBRanker.
5. MMR, using the existing function in rerank/mmr.py
It returns item id, title, category, is_cold and scores for the top k, plus timings in ms for retrieval, rank, rerank and total. Allow k from 1 to 50.
Do not import torch in the serving code: it is not needed, and torch and faiss can clash on Windows.

CORRECTNESS CHECKS
- The live features must equal build_ranker_table for the same users and candidates (toy test, and on 20 real users in the export script), NaN in the same places, tolerance 1e-5.
- scripts/check_serving.py runs the 200 parity users through the live pipeline and compares the top 10 with the frozen stage C lists. Print how many match exactly in the same order. PASS if at least 198 of 200 match, because tiny float differences can swap near-tied items. Otherwise STOP and print the first 3 differences. It runs at the end of the export on Colab, and I run it again on my laptop.

NOTEBOOK: notebooks/09_export_serving.ipynb (new)
Same setup cells as 08_final_test.ipynb, then git pull, run export_serving.py, run check_serving.py, and a last cell with drive.flush_and_unmount(), then print "Safe to close".

TESTS (tiny fake serving folder, random vectors, no real data)
- FAISS top k equals brute-force numpy top k.
- Seen items never appear; no duplicates; k is respected; an unknown user gives the clear error.
- A user with many seen items still gets 100 candidates.
- A cold item can be recommended.
- Live features equal build_ranker_table on toy data.
- The best iteration is used (compare with XGBRanker.predict on a model that stopped early).
- The serving modules do not import torch (check in a fresh Python process).
- The export refuses an empty input file.

FINISH
Run pytest and ruff check src tests scripts. Append 3-5 lines to reports/notes.md (code + toy tests). Do not commit. Tell me what did not match this prompt, and give me the exact steps to download the zip and where to unzip it on Windows.