"""Day 3. Baseline C: user profile = mean of history content vectors; score = cosine."""
from .base import Retriever


class ContentKNN(Retriever):
    def fit(self, train, items, content=None, **kw):
        raise NotImplementedError("Day 3")

    def recommend(self, user_ids, k, seen):
        raise NotImplementedError("Day 3")
