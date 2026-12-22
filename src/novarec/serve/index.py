"""Day 9. FAISS exact index over item tower vectors (cold items included).

Plain words: FAISS is a library that finds the vectors with the largest dot product to a query
vector. IndexFlatIP compares the query with EVERY stored vector ("flat" = no shortcuts, "IP" =
inner product), so the answer is exact, the same as a brute-force numpy top-k. With about 300k
items of 64 numbers this takes a few milliseconds, so no approximate index is needed.
"""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


def build_index(item_vecs: np.ndarray) -> faiss.IndexFlatIP:
    """Exact inner-product index; row r of item_vecs is FAISS id r."""
    v = np.ascontiguousarray(item_vecs, dtype=np.float32)
    if v.ndim != 2:
        raise ValueError(f"item_vecs must be 2-D [n_items, dim], got shape {v.shape}")
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    return index


def save(index: faiss.Index, path) -> None:
    faiss.write_index(index, str(path))


def load(path) -> faiss.Index:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found.")
    return faiss.read_index(str(p))


def search(index: faiss.Index, user_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k rows for ONE user vector, best first: (scores float32 [k'], rows int64 [k']).

    k' = min(k, number of vectors), so there is never -1 padding.
    """
    k = min(int(k), index.ntotal)
    if k <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    q = np.ascontiguousarray(np.asarray(user_vec, dtype=np.float32).reshape(1, -1))
    scores, rows = index.search(q, k)
    return scores[0], rows[0].astype(np.int64)
