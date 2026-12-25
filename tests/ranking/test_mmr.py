import numpy as np

from novarec.rerank.mmr import mmr


def test_lambda_one_keeps_order():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    content = np.eye(4, dtype="float32")
    assert list(mmr(scores, content, k=3, lam=1.0)) == [0, 1, 2]


def test_diversity_pushes_duplicate_down():
    scores = np.array([0.9, 0.89, 0.5])
    content = np.array([[1, 0], [1, 0], [0, 1]], dtype="float32")  # items 0,1 identical
    assert list(mmr(scores, content, k=2, lam=0.5)) == [0, 2]
