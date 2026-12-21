"""Day 1. Download the raw Amazon Reviews 2023 files (reviews + product metadata).

Files are streamed to disk in small pieces, so memory use stays tiny even for the 9 GB file.

Two modes:
- Sample (`--sample-lines N`): read only the first N lines of each file and stop. Fast, for local
  dev. Saved as `<name>.sample.jsonl` so a sample can never be mistaken for the full file.
- Full (default): download the whole file. It is written to `<name>.part` and renamed when it is
  complete. If the connection drops, run again with `--resume` to continue where it stopped.

Run:  python -m novarec.data.download --sample-lines 200000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests
from tqdm import tqdm

from novarec.config import load_config
from novarec.config import path as cfg_path

REPO = "McAuley-Lab/Amazon-Reviews-2023"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/{{file}}"
CHUNK = 1024 * 1024  # read 1 MB at a time
TIMEOUT = (15, 60)  # seconds to connect, seconds to wait for the next bytes


def file_url(repo_path: str) -> str:
    """Web address of a file inside the Hugging Face dataset repo."""
    return URL.format(file=repo_path)


def download_sample(url: str, dest: Path, n_lines: int) -> int:
    """Save the first `n_lines` lines of `url` to `dest`. Returns lines written."""
    written = 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for line in r.iter_lines(chunk_size=CHUNK):
                if not line:
                    continue
                f.write(line + b"\n")
                written += 1
                if written >= n_lines:
                    break  # leaving the `with` closes the connection; the rest is never fetched
    tmp.replace(dest)
    return written


def download_full(url: str, dest: Path, resume: bool = False) -> None:
    """Download the whole file. With `resume`, continue a leftover `.part` file."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if (resume and part.exists()) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}

    with requests.get(url, stream=True, headers=headers, timeout=TIMEOUT) as r:
        if r.status_code == 416:  # "range not satisfiable": we already have every byte
            part.replace(dest)
            return
        r.raise_for_status()
        if have and r.status_code != 206:  # server ignored our Range request: start over
            have = 0
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have else "wb"
        with open(part, mode) as f, tqdm(
            total=total, initial=have, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK):
                f.write(chunk)
                bar.update(len(chunk))

    if total and part.stat().st_size != total:
        raise OSError(f"{dest.name}: got {part.stat().st_size} of {total} bytes; rerun with --resume")
    part.replace(dest)


def download(cfg: dict, sample_lines: int | None = None, resume: bool = False) -> list[Path]:
    """Download reviews and metadata into data/raw/. Returns the files written."""
    raw = cfg_path(cfg, "raw")
    out = []
    for key in ("reviews_file", "meta_file"):
        repo_path = cfg["data"][key]
        name = Path(repo_path).name
        url = file_url(repo_path)
        if sample_lines:
            dest = raw / name.replace(".jsonl", ".sample.jsonl")
            n = download_sample(url, dest, sample_lines)
            print(f"{dest.name}: {n} lines")
        else:
            dest = raw / name
            if dest.exists():
                print(f"{dest.name}: already downloaded, skipping")
            else:
                download_full(url, dest, resume=resume)
        out.append(dest)
    for p in out:
        print(f"{p.name}: {p.stat().st_size / 1e6:,.1f} MB")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample-lines", type=int, help="only fetch the first N lines of each file")
    ap.add_argument("--resume", action="store_true", help="continue a partial full download")
    ap.add_argument("--config", help="override yaml, e.g. configs/dev_small.yaml")
    args = ap.parse_args()
    download(load_config(args.config), args.sample_lines, args.resume)


if __name__ == "__main__":
    main()
