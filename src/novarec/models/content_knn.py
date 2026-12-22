"""Baseline C: user profile = mean of the content vectors of the user's liked items; score = cosine.

Plain words: each item has a vector (a list of numbers describing its text and categories).
A user's "taste vector" is the average of the vectors of items they liked before the cutoff C.
We recommend the catalog items whose vectors point in the most similar direction (cosine).
Cold items have vectors too, so they can be recommended.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from novarec.data import split

from .base import Retriever
from .popularity import CATALOG_WINDOW


class ContentKNN(Retriever):
    def fit(self, train, items, *, cutoffs: dict, window: str, item_index: dict,
            content: np.ndarray | None = None, features_dir: str | Path = "artifacts/features",
            **kw):
        """window: "T0", "T1" or "T2". content: [n_items, d] rows in item_index order
        (default: features_dir/window/content.npy)."""
        C = cutoffs[window]
        self.item_index = item_index
        if content is None:
            content = np.load(Path(features_dir) / window / "content.npy")
        content = np.asarray(content, dtype=np.float32)
        norm = np.linalg.norm(content, axis=1, keepdims=True)
        self.content = content / np.clip(norm, 1e-12, None)         # unit length: dot = cosine

        catalog = split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[window])
        self.catalog_idx = np.array([item_index[i] for i in catalog], dtype=np.int64)
        self.catalog_vecs = self.content[self.catalog_idx]
        self.n_catalog = len(self.catalog_idx)
        # item index -> column in the catalog (-1 = not in the catalog)
        self.col_of_item = np.full(len(item_index), -1, dtype=np.int64)
        self.col_of_item[self.catalog_idx] = np.arange(self.n_catalog)

        # History: liked items before C, one row per (user, item), stored sorted by user.
        h = split.user_history(train, C)[["user_id", "item_id"]].drop_duplicates()
        h = h.assign(idx=h["item_id"].map(item_index)).dropna(subset=["idx"])
        h = h.sort_values("user_id", kind="stable")
        self.hist_items = h["idx"].to_numpy(dtype=np.int64)
        users, starts = np.unique(h["user_id"].to_numpy(), return_index=True)
        ends = np.append(starts[1:], len(h))
        self.hist_range = {u: (s, e) for u, s, e in zip(users, starts, ends)}
        return self

    def _profiles(self, ids):
        """[len(ids), d] unit-length taste vectors; all-zero row if no liked items."""
        out = np.zeros((len(ids), self.content.shape[1]), dtype=np.float32)
        for j, u in enumerate(ids):
            r = self.hist_range.get(u)
            if r is not None:
                out[j] = self.content[self.hist_items[r[0]:r[1]]].mean(axis=0)
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return np.where(n > 1e-12, out / np.clip(n, 1e-12, None), 0).astype(np.float32)

    def score_items(self, user_ids, recs, chunk_size: int = 4096) -> np.ndarray:
        """float32 [n_users, k]: cosine of each item in recs with its user's taste vector.

        Same numbers ContentKNN ranks by. NaN for -1 padding or a user with no liked items.
        """
        recs = np.asarray(recs, dtype=np.int64)
        user_ids = list(user_ids)
        out = np.full(recs.shape, np.nan, dtype=np.float32)
        for s in range(0, len(user_ids), chunk_size):
            prof = self._profiles(user_ids[s:s + chunk_size])
            r = recs[s:s + chunk_size]
            sc = np.einsum("ud,ukd->uk", prof, self.content[np.clip(r, 0, None)])
            ok = (r >= 0) & (np.abs(prof).sum(axis=1) > 0)[:, None]
            out[s:s + len(r)] = np.where(ok, sc, np.nan)
        return out

    def recommend(self, user_ids, k, seen, chunk_size: int = 512):
        """int array [n_users, k] of item indices, best first, seen removed.

        Users are handled in chunks so we never hold a users x catalog table for everyone.
        Rows are padded with -1 for users with no liked items or too few unseen items.
        """
        user_ids = list(user_ids)
        out = np.full((len(user_ids), k), -1, dtype=np.int64)
        kk = min(k, self.n_catalog)
        if kk == 0:
            return out
        for s in range(0, len(user_ids), chunk_size):
            ids = user_ids[s:s + chunk_size]
            prof = self._profiles(ids)
            has = np.abs(prof).sum(axis=1) > 0
            scores = prof @ self.catalog_vecs.T                         # [chunk, catalog] float32
            for j, u in enumerate(ids):
                items_seen = seen.get(u, ()) if hasattr(seen, "get") else ()
                cols = [self.col_of_item[self.item_index[i]] for i in items_seen
                        if i in self.item_index]
                cols = np.array([c for c in cols if c >= 0], dtype=np.int64)
                scores[j, cols] = -np.inf
            top = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
            top_sc = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_sc, axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            top_sc = np.take_along_axis(top_sc, order, axis=1)
            res = np.where(np.isfinite(top_sc), self.catalog_idx[top], -1)
            res[~has] = -1
            out[s:s + len(ids), :kk] = res
        return out
