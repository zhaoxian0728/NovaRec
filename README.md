# NovaRec

Recommends new products with no purchase history by learning from their text, then ranks and diversifies the results. Built on Amazon Sports & Outdoors reviews.

(Technically: cold-start-aware retrieval, ranking and re-ranking on Amazon Reviews 2023, Sports_and_Outdoors.)

New products have no purchase history, so classic recommenders never show them. NovaRec tests whether product **content** (title, category, description) can recover relevant new items **without hurting** recommendations for established ones, then adds an XGBoost ranker and a diversity re-ranker on top, served through FAISS + FastAPI.

> Status: scaffold only. No results yet. Fill the results tables on Day 10.

## Pipeline
`raw reviews + metadata → ETL → leakage-safe time split → content features (TF-IDF→SVD) → 4 retrievers (popularity, MF+BPR, content-kNN, hybrid Two-Tower) → XGBoost ranker (top-100) → MMR re-ranker → FAISS + FastAPI`

## Quick start (VS Code, local)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest            # unimplemented parts show as "skipped": that's expected
```
Then open `docs/06_schedule.md` and follow the days in order, pasting the files in `prompts/` into Claude Code.

## Run the demo
1. **Get the serving files.** Download `serving_bundle.zip` (written by `notebooks/09_export_serving.ipynb`) and unzip it into `artifacts/`, so that `artifacts/serving/settings.json` exists. Optional check: `.venv\Scripts\python.exe scripts\check_serving.py`.
2. **Start the server** from the repo root (it takes a few seconds to load the files; wait for `Application startup complete`):
   ```
   .venv\Scripts\python.exe -m uvicorn novarec.serve.api:app
   ```
3. **Open http://127.0.0.1:8000/docs** in a browser. Try `/demo_users`, then `/history` and `/recommend` for one of those users (click an endpoint → *Try it out* → *Execute*).
4. Optional, in a second terminal: `.venv\Scripts\python.exe scripts\demo_requests.py` prints a full example.
5. Stop the server with **Ctrl+C** in its terminal.

## Folder map
| Path | What |
|---|---|
| `docs/` | Product/project design, architecture, glossary, data & split spec, evaluation spec, schedule, Colab/Kaggle guide, git workflow |
| `prompts/` | One ready-to-paste Claude Code prompt per coding task, in day order (see `prompts/README.md`) |
| `src/novarec/` | The Python package (data, models, ranking, rerank, eval, serve) |
| `configs/` | YAML settings |
| `notebooks/` | Colab/Kaggle runners for GPU/heavy steps |
| `tests/` | Unit tests (toy examples; leakage tests) |
| `data/`, `artifacts/` | Git-ignored; data and trained models |
| `reports/` | `notes.md` daily log, figures |
| `CLAUDE.md` | Rules Claude Code follows in this repo |

## Results (fill on Day 10)
See table templates in `docs/05_evaluation_spec.md`.

## Limitations
See `docs/01_product_and_project_design.md` §9.
