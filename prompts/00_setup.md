# Project setup and sanity check

- **Day:** Day 0
- **Where it runs:** LOCAL (VS Code)
- **Needs GPU:** No
- **Claude should read first:** CLAUDE.md, README.md, docs/08_git_and_workflow.md
- **Done when:** Passing environment, first commit, notes entry.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Check that the scaffold works on my machine and fix anything broken.
1. Confirm `pip install -r requirements.txt && pip install -e .` works (tell me the exact commands for my OS if something fails; torch/faiss may need a different install on Windows/Mac).
2. Run `pytest` and `ruff check src tests`. Expected: a few passes and many skips ("not implemented yet"). Fix real errors only.
3. Open `configs/default.yaml` and explain each section to me in 10 plain lines.
4. Run `git init -b main` if needed and make the first commit (do not commit data or .env).
5. Append a short "Day 0" entry to `reports/notes.md`.
Do not implement any model yet.
