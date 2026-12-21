"""Day 4. Baseline B: matrix factorization trained with BPR loss (64-d). GPU helpful."""
from .base import Retriever


class MFBPR(Retriever):
    def fit(self, train, items, **kw):
        raise NotImplementedError("Day 4")

    def recommend(self, user_ids, k, seen):
        raise NotImplementedError("Day 4")
