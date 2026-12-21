"""Day 3: hand-computed toy examples. Write these BEFORE trusting any model number."""
import numpy as np
import pytest

from novarec.eval.metrics import ndcg_at_k, recall_at_k


def test_recall_toy():
    ranked = np.array([5, 2, 9, 1])
    assert recall_at_k(ranked, {2, 1, 7}, k=3) == pytest.approx(1 / 3)


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k(np.array([1, 2, 3]), {1, 2}, k=3) == pytest.approx(1.0)
    # one relevant item at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1
    assert ndcg_at_k(np.array([9, 8, 1]), {1}, k=3) == pytest.approx(0.5)


def test_ndcg_no_hit_is_zero():
    assert ndcg_at_k(np.array([9, 8, 7]), {1}, k=3) == 0.0
