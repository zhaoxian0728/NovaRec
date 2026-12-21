"""Day 2. Baseline A: s(u,i) = number of train positives of i."""
from .base import Retriever


class Popularity(Retriever):
    def fit(self, train, items, **kw):
        raise NotImplementedError("Day 2")

    def recommend(self, user_ids, k, seen):
        raise NotImplementedError("Day 2")
