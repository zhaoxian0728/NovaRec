"""Day 1. Fetch raw files (reviews + metadata) for Sports_and_Outdoors.

TODO(Day 1): implement streaming download (requests, stream=True) from the Hugging Face repo
McAuley-Lab/Amazon-Reviews-2023 into data/raw/. Support `--sample-lines N` to fetch only the
first N lines for local dev. Never load the whole file into memory.
"""


def download(cfg: dict, sample_lines: int | None = None) -> None:
    raise NotImplementedError("Day 1")
