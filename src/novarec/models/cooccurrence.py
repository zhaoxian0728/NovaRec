"""Co-occurrence: products are linked if the same people liked both.

Plain words
-----------
* like = an interaction with label 1. Only likes with ts < as_of count, where as_of is the cutoff of
  the window. The first line of fit() drops everything else.
* C[a, b] = the number of people who liked both a and b.
* strength S[a, b] = C[a, b] / (sqrt(n[a] * n[b]) + shrink), with n = the number of people who liked
  a product. The division stops very popular products from being linked to everything, and `shrink`
  makes links that rest on only a few people weaker.
* sparse = only the values that are not 0 are stored. A full product x product table would not fit
  in memory.

A brand-new product has no likes yet, so it has no links and all its clues are 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from novarec.data import split

from .base import Retriever
from .popularity import CATALOG_WINDOW

# The three clues, in the order features() returns them.
COOC_COLS = ("cooc_people", "cooc_strength", "cooc_last")


def _read(table: sparse.csr_matrix, first: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Row j of table at the columns cols[first[j]:first[j + 1]], for every j; 0 = nothing stored.

    Writes one row at a time into a full-length line of zeros. Sorting the rows for a search would
    take most of the time: one person can be linked to many thousands of products."""
    out = np.empty(len(cols), dtype=np.float32)
    line = np.zeros(table.shape[1], dtype=np.float32)
    for j in range(table.shape[0]):
        a, b = table.indptr[j], table.indptr[j + 1]
        line[table.indices[a:b]] = table.data[a:b]
        out[first[j]:first[j + 1]] = line[cols[first[j]:first[j + 1]]]
        line[table.indices[a:b]] = 0
    return out


class CoOccurrence(Retriever):
    def __init__(self, max_likes_per_user: int = 100, shrink: float = 10,
                 users_per_block: int = 2000):
        if max_likes_per_user < 1 or users_per_block < 1 or shrink < 0:
            raise ValueError("max_likes_per_user and users_per_block must be at least 1, and shrink "
                             "must not be negative")
        self.max_likes, self.shrink, self.block = max_likes_per_user, shrink, users_per_block

    def fit(self, train, items, *, cutoffs: dict, window: str, item_index: dict, **kw):
        """window: "T0", "T1" or "T2"; as_of = cutoffs[window]. item_index: {item_id: row}."""
        likes = split.user_history(train, cutoffs[window])[["user_id", "item_id", "ts"]]
        self.item_index = item_index
        # Codes follow the sorted ids, so "largest code" means "largest item_id".
        u, users = pd.factorize(likes["user_id"], sort=True)
        i, liked = pd.factorize(likes["item_id"], sort=True)
        self.users, self.liked = pd.Index(users), pd.Index(liked)

        # One row per (person, product) with its newest time; a tie in time: largest item_id last.
        h = pd.DataFrame({"u": u, "i": i, "ts": likes["ts"].to_numpy()})
        h = h.sort_values(["u", "ts", "i"]).drop_duplicates(["u", "i"], keep="last")
        h = h.groupby("u", sort=False).tail(self.max_likes)
        self.last = h.drop_duplicates("u", keep="last")["i"].to_numpy()       # person -> newest like

        self.B = sparse.csr_matrix(
            (np.ones(len(h), dtype=np.float32), (h["u"].to_numpy(), h["i"].to_numpy())),
            shape=(len(users), len(liked)))
        self.C = (self.B.T @ self.B).tocsr()
        self.C.setdiag(0)
        self.C.eliminate_zeros()
        self.C.sort_indices()
        n = np.bincount(h["i"], minlength=len(liked)).astype(np.float64)
        a = np.repeat(np.arange(len(liked)), np.diff(self.C.indptr))          # row of each value
        self.S = self.C.copy()
        self.S.data = (self.C.data / (np.sqrt(n[a] * n[self.C.indices]) + self.shrink)
                       ).astype(np.float32)

        # liked product -> its row in item_index, -1 = may not be recommended
        catalog = split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[window])
        self.n_catalog = len(catalog)
        self.catalog_row = np.full(len(liked), -1, dtype=np.int64)
        at = self.liked.get_indexer(catalog)
        rows = np.array([item_index[x] for x in catalog], dtype=np.int64)
        self.catalog_row[at[at >= 0]] = rows[at >= 0]
        return self

    def features(self, user_ids, item_ids) -> pd.DataFrame:
        """The three clues for each (user_ids[j], item_ids[j]); float32, same order, 0 = no link.

        cooc_people: log1p of the sum of C[h, item] over the person's likes h.
        cooc_strength: the sum of S[h, item]. cooc_last: S[newest like, item].
        """
        u, i = self.users.get_indexer(user_ids), self.liked.get_indexer(item_ids)
        out = np.zeros((len(u), len(COOC_COLS)), dtype=np.float32)
        rows = np.flatnonzero((u >= 0) & (i >= 0))
        rows = rows[np.argsort(u[rows], kind="stable")]                       # person by person
        people, start = np.unique(u[rows], return_index=True)
        start = np.append(start, len(rows))
        for s in range(0, len(people), self.block):
            ids = people[s:s + self.block]
            first = start[s:s + len(ids) + 1]
            r, likes = rows[first[0]:first[-1]], self.B[ids]
            out[r, 0] = np.log1p(_read(likes @ self.C, first - first[0], i[r]))
            out[r, 1] = _read(likes @ self.S, first - first[0], i[r])
        if len(rows):
            out[rows, 2] = np.asarray(self.S[self.last[u[rows]], i[rows]]).ravel()
        return pd.DataFrame(out, columns=list(COOC_COLS))

    def recommend(self, user_ids, k, seen):
        """int array [n_users, k] of item indices, highest cooc_strength first, seen removed.

        Only products with a strength above 0; the rest of a row is -1. Equal strengths: the lower
        item index comes first, so the result is the same every time.
        """
        user_ids = list(user_ids)
        out = np.full((len(user_ids), k), -1, dtype=np.int64)
        codes = self.users.get_indexer(user_ids)
        known = np.flatnonzero(codes >= 0)
        for s in range(0, len(known), self.block):
            rows = known[s:s + self.block]
            scores = self.B[codes[rows]] @ self.S
            for j, a, b in zip(rows, scores.indptr[:-1], scores.indptr[1:]):
                item, strength = self.catalog_row[scores.indices[a:b]], scores.data[a:b]
                items_seen = seen.get(user_ids[j], ()) if hasattr(seen, "get") else ()
                gone = [self.item_index[x] for x in items_seen if x in self.item_index]
                ok = (item >= 0) & (strength > 0) & ~np.isin(item, gone)
                item, strength = item[ok], strength[ok]
                if len(item) > k:                         # sort only what can reach the top k
                    ok = strength >= np.partition(strength, -k)[-k]
                    item, strength = item[ok], strength[ok]
                top = item[np.lexsort((item, -strength))][:k]
                out[j, :len(top)] = top
        return out
