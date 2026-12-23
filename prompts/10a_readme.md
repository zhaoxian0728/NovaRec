# Final README with results, CIs and limitations

- **Day:** Day 10
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, README.md, docs/01 (sections 1-6 and 9), docs/02, docs/05 (table templates), docs/06, reports/notes.md, every reports/*.csv, reports/figures/, configs/final.yaml, scripts/, notebooks/
- **Done when:** finished README, honest results, clean repo.

---

Context: this is the NovaRec repo. Follow CLAUDE.md's hard rules. The project is finished: do not train, tune, re-score or change any model, pipeline or result. The readers are internship recruiters (who skim for 30 seconds) and engineers (who check details). Write in plain, simple English. Explain each metric in a few words the first time it appears. No hype words.

NUMBERS
- Every result number must come from a file in reports/ (test_retrieval.csv, test_stages.csv, test_criteria.csv, latency.csv, the val_*.csv files) or from reports/notes.md. Never type a number from memory.
- Test numbers are the main results. Validation numbers may appear only where they explain a decision, and must be labelled "validation".
- If a file and the notes disagree, or a number I give below does not match its file, tell me instead of choosing one.
- After writing, check every number in the README against its source file and show me the list: number, source, match or not.

README STRUCTURE
Use these 10 parts in this order. Put one emoji on each main heading, as shown, and none elsewhere. Sections 1-5 are for recruiters: keep the visible text short.

1. Title "NovaRec", one-sentence description, and simple static shields.io badges for Python, PyTorch, XGBoost and FastAPI. No build, coverage or licence badge unless the repo really has one.

2. "🌟 Highlights": 5 bullets at most. Recall@100 against popularity (about 2.7x), NDCG@10 gain from the ranker (about 24%), HTTP p95 latency on a laptop, and 4 of 5 pre-set success criteria passed. The last bullet names the one that failed: the hybrid did not beat content-kNN on new items.

3. "ℹ️ Overview": the problem (new products have no purchase history), what NovaRec does, and the data size. Then this text, with only light edits:
   "I built NovaRec to learn how recommendation systems work by building one end to end. I wanted hands-on experience with cleaning messy data, engineering features and finding useful signals, then comparing different algorithms fairly on the same data."
   End with one author line linking to https://github.com/zhaoxian0728.

4. "🧭 How it works": a mermaid diagram that renders on GitHub: raw reviews and metadata -> cleaning (ETL) -> time split -> text features -> Two-Tower top 100 -> XGBoost ranker -> MMR -> API. Then one line per stage saying what it does and why.

5. "📊 Results" on the test set, scored once.
   Always visible:
   - Table 1, retrieval: Popularity, MF+BPR (untuned), ContentKNN, Two-Tower. Columns: Recall@100 for all items and for new (cold) items.
   - Table 2, stages A-C: NDCG@10 and diversity. Say that C is the final system.
   - One or two figures: test_retrieval.png and test_stages.png.
   - "What this means", in plain words: how it compares with popularity; that criterion 1 FAILED and why the hybrid probably lost to ContentKNN on new items; what the ranker and MMR changed; why absolute scores are low (300,656 items, short histories, full-catalog ranking).
   Inside <details><summary>...</summary> sections, with a blank line after the summary so that the tables render:
   - Full retrieval results with 95% CIs, using the docs/05 template: Recall@100 for all, cold, long-tail and warm, plus NDCG@10.
   - Full stage results A-D: NDCG@10 all and cold, diversity, cold share, paired difference to the stage before with its CI, and why the hand-set rules (D) were left out (validation).
   - The five success criteria with PASS or FAIL and the numbers.
   - Latency: p50 and p95 per stage and over HTTP, the machine, and that it is one user at a time and not a load test. Include latency.png.
   - Ablation (validation), with val_ablation.png, if those files exist.

6. "🚀 Demo": keep the existing "Run the demo" content if there is one, shortened. Add one short real example from scripts/demo_requests.py: what the person liked and what NovaRec suggested. Shorten the user id. Include the weak suggestions, not only the good ones. If I have saved a screenshot of /recommend in reports/figures/, use it.

7. "🔬 Fair testing": time split T0 < T1 < T2, features built only from the past, tamper tests, rehearsal on validation, frozen lists, test scored once.

8. "⬇️ Run it yourself": requirements, setup commands for Windows and Mac/Linux, then the scripts and notebooks in order. Say which steps need a GPU, that the data and models are not in the repo, and what someone can run without them (the tests).

9. "⚠️ Limitations and next steps". Use docs/01 section 9 and add:
   - a cold item is in the catalog only if it got a review in the scoring period, so cold results, and the ranker's cold gain, may be better than in a real shop
   - the ranker's cold gain on the test comes from very few users
   - MF+BPR was not tuned, so the comparison with it is not fully fair
   - one random seed
   - the hybrid was tuned by a small search on validation
   Next steps: first, add ContentKNN candidates to the Two-Tower's 100, checked on validation and clearly labelled as version 2, because this test set is already used. Then tune MF+BPR and run several seeds.

10. "📁 Project structure and credits": a short folder table, the data source with the citation the dataset page asks for, and the tools used.

Every image link must point to a file that is committed; if git ignores a figure, tell me the exact git add -f command.
Do not add a contributing section or a "pip install novarec" line.
Do not compare our scores with published papers as if they were the same task.
Remove "scaffold only" and every "fill on Day 10" text.

CLEAN-UP (small and safe)
- Tick all days in docs/06_schedule.md.
- List leftover stubs, dead code, unused files and wrong statements in docs/ (for example, a test split of 10% when 15% was used, or results/ instead of reports/). Fix wrong facts in docs/ and README. Ask me before you delete any file or code.
- Clear notebook outputs.
- Check that git tracks no data, model files, zip files, secrets or .env, and that no file above 5 MB is tracked.
- Keep prompts/ and reports/notes.md: they show how the project was built.

FINISH
Run pytest and ruff check src tests scripts. Append 3-5 lines to reports/notes.md. Do not commit. Show me: the number check, the list of things you found but did not change, and a two-line project description that I can use as the GitHub "About" text.