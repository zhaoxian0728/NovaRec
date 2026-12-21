"""Shared setup for Colab/Kaggle notebooks: detect platform, clone/pull repo, link data+artifacts to persistent storage."""
import importlib, os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/zhaoxian0728/NovaRec.git"


def setup(repo_url: str = REPO_URL):
    on_colab = "google.colab" in sys.modules or os.path.exists("/content")
    on_kaggle = os.path.exists("/kaggle")
    if on_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        persist, work = Path("/content/drive/MyDrive/novarec"), Path("/content")
    elif on_kaggle:
        persist, work = Path("/kaggle/working/persist"), Path("/kaggle/working")
    else:
        return Path.cwd()                      # local: nothing to do
    persist.mkdir(parents=True, exist_ok=True)
    repo = work / "NovaRec"
    if repo.exists():
        subprocess.run(["git", "-C", str(repo), "pull"], check=False)
    else:
        subprocess.run(["git", "clone", repo_url, str(repo)], check=True)
    os.chdir(repo)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
    sys.path.insert(0, str(repo / "src"))
    importlib.invalidate_caches()
    for name in ("data", "artifacts"):
        target = persist / name
        target.mkdir(parents=True, exist_ok=True)
        link = repo / name
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            subprocess.run(["rm", "-rf", str(link)])
        link.symlink_to(target)
    try:
        import torch
        print("GPU available:", torch.cuda.is_available())
    except ImportError:
        pass
    return repo
