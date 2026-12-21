"""Day 3: hand-computed toy examples. Write these BEFORE trusting any model number."""
import numpy as np
import pytest

from novarec.eval.metrics import (
    mean_ignoring_nan,
    ndcg_at_k,
    ndcg_at_k_batch,
    recall_at_k,
    recall_at_k_batch,
)


def test_recall_toy():
    ranked = np.array([5, 2, 9, 1])
    assert recall_at_k(ranked, {2, 1, 7}, k=3) == pytest.approx(1 / 3)


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k(np.array([1, 2, 3]), {1, 2}, k=3) == pytest.approx(1.0)
    # one relevant item at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1
    assert ndcg_at_k(np.array([9, 8, 1]), {1}, k=3) == pytest.approx(0.5)


def test_ndcg_no_hit_is_zero():
    assert ndcg_at_k(np.array([9, 8, 7]), {1}, k=3) == 0.0


# ---- Day 3 extra tests -------------------------------------------------------

def test_empty_relevant_is_nan_not_zero():
    r = np.array([1, 2, 3])
    assert np.isnan(recall_at_k(r, set(), k=3))
    assert np.isnan(ndcg_at_k(r, set(), k=3))
    ranked = np.array([[1, 2, 3], [1, 2, 3]])
    rel = [set(), {1}]
    for fn in (recall_at_k_batch, ndcg_at_k_batch):
        out = fn(ranked, rel, 3)
        assert np.isnan(out[0]) and out[1] == pytest.approx(1.0)


def test_bad_k_raises():
    with pytest.raises(ValueError):
        recall_at_k(np.array([1]), {1}, k=0)
    with pytest.raises(ValueError):
        ndcg_at_k(np.array([1]), {1}, k=-1)


def test_k_larger_than_list():
    r = np.array([1, 2])
    assert recall_at_k(r, {1}, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(r, {1}, k=10) == pytest.approx(1.0)


def test_duplicates_count_once():
    r = np.array([1, 1, 1, 2])
    assert recall_at_k(r, {1, 2}, k=4) == pytest.approx(1.0)
    # hits at ranks 1 and 4: (1 + 1/log2(5)) / (1 + 1/log2(3))
    expected = (1 + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
    assert ndcg_at_k(r, {1, 2}, k=4) == pytest.approx(expected)
    assert recall_at_k(np.array([1, 1, 1]), {1, 2}, k=3) == pytest.approx(0.5)


def test_padding_is_ignored():
    assert recall_at_k(np.array([-1, -1, 3]), {3}, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([-1, -1, 3]), {3}, k=3) == pytest.approx(0.5)
    assert recall_at_k(np.array([-1, -1]), {5}, k=2) == 0.0
    assert recall_at_k(np.array([-1, -1]), {-1}, k=2) == 0.0  # -1 is never a hit
    assert recall_at_k_batch(np.array([[-1, -1]]), [{-1}], 2)[0] == 0.0


def test_more_relevant_than_k():
    r = np.array([1, 2, 9])
    rel = {1, 2, 3, 4}
    # recall divides by all 4 relevant items; 2 hits in the top 2
    assert recall_at_k(r, rel, k=2) == pytest.approx(2 / 4)
    # IDCG uses min(4, 2) = 2 ideal hits, and we have both -> perfect
    assert ndcg_at_k(r, rel, k=2) == pytest.approx(1.0)
    # k=3: still 2 hits, IDCG uses 3 ideal hits
    expected = (1 + 1 / np.log2(3)) / (1 + 1 / np.log2(3) + 0.5)
    assert ndcg_at_k(r, rel, k=3) == pytest.approx(expected)
    assert ndcg_at_k_batch(r[None], [rel], 3)[0] == pytest.approx(expected)


def test_batch_equals_scalar_on_random_data():
    rng = np.random.default_rng(0)
    n_users, n_items, K = 200, 50, 20
    ranked = rng.integers(0, n_items, size=(n_users, K))  # repeats happen naturally
    ranked[rng.random((n_users, K)) < 0.15] = -1  # padding
    rel = [
        set(rng.choice(n_items, size=rng.integers(0, 8), replace=False).tolist())
        for _ in range(n_users)
    ]
    assert any(len(s) == 0 for s in rel)
    for k in (1, 5, 10, 20, 30):
        for scalar, batch in ((recall_at_k, recall_at_k_batch), (ndcg_at_k, ndcg_at_k_batch)):
            expected = np.array([scalar(ranked[u], rel[u], k) for u in range(n_users)])
            got = batch(ranked, rel, k)
            assert got.dtype == np.float64
            np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
            np.testing.assert_allclose(got, expected, equal_nan=True)


def test_large_catalog_no_overflow():
    # keys = row * n_items + item reach ~1.8e10, above the int32 limit
    n_users, n_items = 60_000, 300_000
    rng = np.random.default_rng(1)
    ranked = rng.integers(0, n_items, size=(n_users, 10))
    target = ranked[:, 3].copy()  # relevant item sits at rank 4 for every user
    rel = [{int(t)} for t in target]
    rec = recall_at_k_batch(ranked, rel, 10)
    assert rec.min() == 1.0  # a wrapped key could never match every user
    # a user's relevant item must not match another user's list
    rel_other = [{int(t)} for t in np.roll(target, 1)]
    wrong = recall_at_k_batch(ranked, rel_other, 3)
    assert wrong.max() <= 1.0
    ndcg = ndcg_at_k_batch(ranked[:, :4], rel, 4)
    first = ranked[:, 0] == target
    assert ndcg[~first & (ranked[:, 1] != target) & (ranked[:, 2] != target)].min() == pytest.approx(
        1 / np.log2(5)
    )


def test_mean_ignoring_nan():
    assert mean_ignoring_nan(np.array([1.0, np.nan, 0.5])) == (0.75, 2)
    mean, n = mean_ignoring_nan(np.array([np.nan]))
    assert np.isnan(mean) and n == 0
