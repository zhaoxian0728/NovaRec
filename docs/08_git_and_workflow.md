# 08 · Git & Daily Workflow

```bash
cd NovaRec
git init -b main
git add . && git commit -m "Initial scaffold"
# create an empty repo on GitHub, then:
git remote add origin https://github.com/zhaoxian0728/NovaRec.git
git push -u origin main
```
- One branch per day is optional; a commit per finished prompt is enough (`day2: leakage-safe split + tests`).
- Never commit data, `.env`, model weights, `kaggle.json`.
- Clear heavy notebook outputs before committing (`jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).

## Using the prompts
1. Open VS Code in this folder; start Claude Code (terminal `claude` or the extension). It auto-reads `CLAUDE.md`.
2. Open the day's file in `prompts/`, copy everything below the `---` line, paste into Claude Code.
3. Let it implement + test; review the diff; commit.
4. Prompts marked **GPU** end with "make the notebook cell"; run that notebook on Colab/Kaggle.

## Definition of done for any prompt
Code + unit test (toy data) + docstring + config entry + short note in `reports/notes.md` + committed.
