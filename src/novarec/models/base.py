"""Common interface: every retriever returns scores over the FULL eligible catalog."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class Retriever(ABC):
    @abstractmethod
    def fit(self, train, items, **kw) -> "Retriever": ...

    @abstractmethod
    def recommend(self, user_ids, k: int, seen: dict) -> np.ndarray:
        """Return int array [n_users, k] of item indices, best first, seen items removed."""
