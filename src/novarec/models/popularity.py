"""Baseline A: score of an item = number of POSITIVE interactions (label 1) before the cutoff C.

Plain words: every user gets the same list, "most popular first", minus what they already saw.
So we sort the catalog once and never build a users x items score table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from novarec.data import split

from .base import Retriever

# Retriever cutoff -> which eligible-catalog window it is used for.
CATALOG_WINDOW = {"T0": "ranker_A", "T1": "validation", "T2": "test"}


def load_cutoffs(path: str | Path = "artifacts/cutoffs.json") -> dict:
    return json.loads(Path(path).read_text())


def load_item_index(path: str | Path = "artifacts/features/item_index.json") -> dict:
    return json.loads(Path(path).read_text())


class Popularity(Retriever):
    def fit(self, train, items, *, cutoffs: dict, window: str, item_index: dict,
            seed: int = 42, **kw):
        """Count positives before cutoffs[window] and sort the eligible catalog once.

        window: "T0", "T1" or "T2". item_index: {item_id: row} from item_index.json.
        """
        C = cutoffs[window]
        self.item_index = item_index
        counts = split.classify_items(train, items, C)[1]          # positives with ts < C
        catalog = split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[window])
        idx = np.array([item_index[i] for i in catalog], dtype=np.int64)
        score = counts.reindex(catalog).fillna(0).to_numpy()
        order = np.argsort(idx, kind="stable")                      # fixed base order
        idx, score = idx[order], score[order]
        # Ties: every item with 0 positives (all cold items too) has the same score. A seeded
        # random permutation breaks ties, so results are identical on every run.
        tiebreak = np.random.default_rng(seed).permutation(len(idx))
        rank = np.lexsort((tiebreak, -score))                       # last key = main key
        self.ranking = idx[rank]                                    # item indices, best first
        self.scores = score[rank]
        self.n_catalog = len(idx)
        return self

    def recommend(self, user_ids, k, seen, chunk_size: int = 2048):
        """int array [n_users, k] of item indices, best first, seen removed.

        If a user has fewer than k unseen items the row is padded with -1.
        """
        out = np.full((len(user_ids), k), -1, dtype=np.int64)
        for s in range(0, len(user_ids), chunk_size):
            ids = user_ids[s:s + chunk_size]
            seen_idx = []
            for u in ids:
                items_seen = seen.get(u, ()) if hasattr(seen, "get") else ()
                seen_idx.append(np.array([self.item_index[i] for i in items_seen
                                          if i in self.item_index], dtype=np.int64))
            # First k + (number seen) entries always contain k unseen ones (if they exist).
            for j, sidx in enumerate(seen_idx):
                head = self.ranking[:k + len(sidx)]
                keep = head[~np.isin(head, sidx)][:k]
                out[s + j, :len(keep)] = keep
        return out
