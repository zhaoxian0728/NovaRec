# Final README with results, CIs and limitations

- **Day:** Day 10
- **Where it runs:** LOCAL
- **Needs GPU:** No
- **Claude should read first:** docs/05_evaluation_spec.md templates, results/*.csv
- **Done when:** Finished README, clean repo.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Write the final README.md: one-paragraph problem, pipeline diagram (ascii or mermaid), how to reproduce (commands in order, which steps need GPU), results tables filled from results/test_*.csv with CIs (use the templates in docs/05), the five success criteria with PASS/FAIL, 3-4 figures, what the ranker and re-ranker did to cold items, honest limitations (docs/01 section 9), and "what I would do next". Plain language, no hype, report negative results as they are. Also clean up: remove dead code, make sure `pytest` and `ruff check` pass, clear notebook outputs, and verify .gitignore keeps data out of git.
