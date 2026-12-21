# Download / stream raw data (sample first)

- **Day:** Day 1
- **Where it runs:** LOCAL for the sample; full file on COLAB/KAGGLE (CPU is fine, needs internet)
- **Needs GPU:** No
- **Claude should read first:** docs/04_data_and_split_spec.md, src/novarec/data/download.py
- **Done when:** data/raw/ sample files; CLI; test.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement `novarec.data.download` for the Amazon Reviews 2023 Sports_and_Outdoors files on Hugging Face repo `McAuley-Lab/Amazon-Reviews-2023` (paths are in configs/default.yaml: reviews_file, meta_file).
Requirements:
- Use `requests` with `stream=True` (or `huggingface_hub` if you prefer, but never load whole files in memory).
- Add `--sample-lines N` to fetch only the first N lines (for local dev) and `--resume` to continue a partial download.
- Verify the exact file URLs actually exist by checking the repo listing; if a path in the config is wrong, fix the config and tell me.
- CLI entry: `python -m novarec.data.download --sample-lines 200000`.
- Write to data/raw/. Print file sizes when done.
Test with a tiny sample (e.g. 1000 lines) and write a unit test that mocks the HTTP stream.
Then give me the exact 3 commands I run on Colab/Kaggle for the full download (I will run them there).
