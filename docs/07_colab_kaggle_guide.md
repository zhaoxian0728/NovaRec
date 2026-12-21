# 07 · Colab / Kaggle Guide

You write code in **VS Code**; heavy runs happen on **Google Colab** or **Kaggle**. Both pull your code from GitHub.

## Which one when
| | Colab | Kaggle |
|---|---|---|
| GPU | T4 (free, limited), better with paid | T4×2 / P100, ~30 GPU h/week free |
| Session | ~12 h max, idle disconnects, **disk wiped** | ~9–12 h per session, outputs saved as dataset |
| Storage | Mount **Google Drive** | `/kaggle/working` (20 GB) + Datasets |
| Good for | Interactive work, Drive persistence | Long GPU runs, internet-on for downloads |
Tip: use whichever has quota left; notebooks are written to work in both (`notebooks/_env.py`).

## One-time setup
1. Push this repo to GitHub (private is fine).
2. **Colab**: add a GitHub token in *Secrets* (key icon) named `GH_TOKEN` if repo is private. **Kaggle**: Add-ons → Secrets → `GH_TOKEN`; turn **Internet on**.
3. In Drive create `MyDrive/novarec/` (artifacts + data live here).

## Every session
Run the first cell of any notebook (`00_colab_setup.ipynb` does all of this):
```python
!git clone https://github.com/zhaoxian0728/NovaRec.git   # or git pull
%cd NovaRec
!pip install -q -r requirements.txt && pip install -q -e .
from google.colab import drive; drive.mount('/content/drive')   # Colab only
```
Then point data/artifact dirs at Drive: symlink `data` and `artifacts` → `/content/drive/MyDrive/novarec/{data,artifacts}` (done by `notebooks/_env.py`).
GPU check: `import torch; print(torch.cuda.is_available())` (Runtime → Change runtime type → GPU).

## Survive disconnects
- Save a checkpoint **every epoch** to Drive; make training scripts **resumable**.
- Write finished artifacts to Drive immediately; never leave them only in `/content`.
- Long download? Run it in chunks with resume (`download.py` should support `--resume`).
- Keep the screen awake; don't rely on the session lasting.

## Downloading the 9 GB reviews file
Needs internet (Colab ok; Kaggle only with Internet on). Stream and filter on the fly so only the small Parquet reaches Drive. Do NOT save the raw jsonl to Drive unless you have space (~13 GB for both).

## Getting results back to VS Code
Small artifacts (`content.npy`, `two_tower_*.pt`, `candidates_*.parquet`, `faiss.index`, `results/*.csv`) → download from Drive into your local `artifacts/` for the Day 9 CPU demo. Big files stay on Drive.

## Which task needs what
| Task | Resource |
|---|---|
| ETL on full file | CPU, lots of disk/time → Colab/Kaggle CPU |
| TF-IDF/SVD, split, popularity, kNN | CPU, RAM ~8–12 GB |
| MF+BPR, Two-Tower | **GPU** |
| Ranker features / XGBoost | CPU high-RAM (GPU optional: `tree_method="hist", device="cuda"`) |
| FAISS, FastAPI, latency | Local CPU |

## Keep in git, keep out of git
In git: code, configs, notebooks (clear big outputs), docs, small result CSVs. Out of git: raw/processed data, model weights (use Drive).
