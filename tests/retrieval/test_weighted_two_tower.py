"""WeightedTwoTower on toy data (CPU). The toy data is the one of test_two_tower.py."""
import numpy as np
import pandas as pd
import pytest
import torch

from novarec.models.two_tower import LOGQ_SMOOTH, TwoTower
from novarec.models.weighted_two_tower import WeightedTwoTower
from tests.retrieval.test_two_tower import CONTENT, CUT, INDEX, LEAF, PARAMS, toy, weights

EXTRA = pd.DataFrame([
    ("g0u0", "x", 60, 0.5),           # x has no like at all; likes of g0u0: a1 at 10, a2 at 20, a3 at 30
    ("g0u0", "b1", 20, 0.25),         # the same time as a2, so only a1 counts
    ("g1u3", "a0", 1, 0.5),           # before the first like: zeros
    ("g1u3", "x", 150, 0.25),
    ("lowonly", "b0", 50, 0.5)],      # a person the Two-Tower does not know: left out
    columns=["user_id", "item_id", "ts", "weight"])
USERS = ["g0u0", "g0u5", "g1u3", "g1u7", "lowonly"]


def fit(cls=WeightedTwoTower, params=PARAMS, inter=None, seed=0, **kw):
    ev, items, _ = toy()
    return cls().fit(ev if inter is None else inter, items, cutoffs=CUT, window="T1", item_index=INDEX,
                     params=params, seed=seed, content=CONTENT, leaf=LEAF, device="cpu", verbose=False,
                     **kw)


def lists(model, k=10):
    return model.recommend(USERS, k, toy()[2])


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(weights(a), weights(b), strict=True))


@pytest.mark.parametrize("extra", [None, EXTRA.iloc[:0]])
@pytest.mark.parametrize("change", [{}, {"logq": False}, {"epochs": 2}])
def test_without_extra_pairs_it_is_two_tower(extra, change):
    a, b = fit(TwoTower, dict(PARAMS, **change)), fit(params=dict(PARAMS, **change), extra=extra)
    assert same_weights(a, b) and np.array_equal(lists(a), lists(b)) and a.history == b.history


def test_the_same_start_and_the_same_people():
    start = dict(PARAMS, epochs=0)                                 # no training: the starting weights
    a, b = fit(TwoTower, start), fit(params=start, extra=EXTRA)
    assert same_weights(a, b) and a.users == b.users
    assert np.array_equal(a.user_hist, b.user_hist)                # the taste for recommending
    a, b = fit(TwoTower), fit(extra=EXTRA)
    assert not same_weights(a, b)                                  # but they learn something else
    assert np.array_equal(a.user_hist, b.user_hist)


def test_extra_pairs_come_after_the_unchanged_likes():
    a, b = fit(TwoTower, dict(PARAMS, epochs=0)), fit(params=dict(PARAMS, epochs=0), extra=EXTRA)
    n = len(a.train_u)
    assert b.n_extra == 4 and len(b.train_u) == len(b.train_i) == len(b.pair_hist) == n + 4
    for x in ("train_u", "train_i", "pair_hist"):
        assert np.array_equal(getattr(a, x), getattr(b, x)[:n])
    known = EXTRA.iloc[:4]
    assert [b.users[u] for u in b.train_u[n:]] == known["user_id"].tolist()
    assert b.train_i[n:].tolist() == [INDEX[i] for i in known["item_id"]]
    assert b.pair_weight.tolist() == [1.0] * n + known["weight"].tolist()


def test_taste_input_equals_a_slow_calculation():
    m = fit(params=dict(PARAMS, epochs=0), extra=EXTRA)
    inter, n = toy()[0], len(m.train_u) - m.n_extra
    for j, row in enumerate(EXTRA.iloc[:4].itertuples()):
        liked = [INDEX[e.item_id] for e in inter.itertuples()
                 if e.user_id == row.user_id and e.label == 1 and e.ts < row.ts]
        want = np.mean([CONTENT[i] for i in liked], axis=0) if liked else np.zeros(4)
        assert np.allclose(m.pair_hist[n + j], want, atol=1e-6)
    assert np.allclose(m.pair_hist[n + 1], CONTENT[INDEX["a1"]])   # strictly earlier only
    assert (m.pair_hist[n + 2] == 0).all()


def test_logq_counts_every_pair_as_one_and_products_are_trained():
    a, b = fit(TwoTower, dict(PARAMS, epochs=0)), fit(params=dict(PARAMS, epochs=0), extra=EXTRA)
    count = dict.fromkeys(INDEX, 0)
    inter = toy()[0]
    for i in inter.loc[(inter["label"] == 1) & (inter["ts"] < 200), "item_id"]:
        count[i] += 1
    for i in EXTRA["item_id"][:4]:
        count[i] += 1
    total = sum(count.values()) + LOGQ_SMOOTH * len(INDEX)
    want = [np.log((count[i] + LOGQ_SMOOTH) / total) for i in INDEX]
    assert np.allclose(b.log_q.numpy(), want, atol=1e-6)
    assert not a.trained[INDEX["x"]] and b.trained[INDEX["x"]]
    assert not b.trained[INDEX["cold"]] and (a.n_untrained, b.n_untrained) == (2, 1)
    b.params["id_dropout"] = 0                                     # x now uses its own ID vector
    own = b.model.item_vec(torch.tensor([INDEX["x"]]), torch.tensor([False]))
    assert np.allclose(b.item_embeddings()[b.col_of_item[INDEX["x"]]], own.detach().numpy()[0],
                       atol=1e-6)


@pytest.mark.parametrize("logq", [True, False])
def test_weighted_loss_of_one_batch(logq):
    m = fit(params=dict(PARAMS, epochs=1, id_dropout=0.0, logq=logq), extra=EXTRA)
    n = len(m.train_u)
    batch = np.array([0, 5, 9, n - 1, n - 2, n - 3, n - 4])        # likes and all extra pairs
    U = m.model.user_vec(torch.as_tensor(m.train_u[batch]), torch.as_tensor(m.pair_hist[batch]))
    V = m.model.item_vec(torch.as_tensor(m.train_i[batch]), torch.zeros(7, dtype=torch.bool))
    U, V = U.detach().numpy().astype(float), V.detach().numpy().astype(float)
    top = bottom = 0.0
    for j, row in enumerate(batch):
        scores = {}
        for c, col in enumerate(batch):
            repeated = m.train_u[col] == m.train_u[row] or m.train_i[col] == m.train_i[row]
            if c == j or not repeated:
                scores[c] = U[j] @ V[c] / PARAMS["tau"] - logq * m.log_q[m.train_i[col]].item()
        loss = np.log(sum(np.exp(s) for s in scores.values())) - scores[j]
        top += m.pair_weight[row] * loss
        bottom += m.pair_weight[row]
    got = m._batch_loss(batch, torch.Generator().manual_seed(0)).item()
    assert got == pytest.approx(top / bottom, rel=1e-4)
    assert len(set(m.pair_weight[batch])) == 3


def test_with_weights_of_one_the_loop_is_the_one_of_two_tower():
    a, b = fit(params=dict(PARAMS, epochs=2), extra=EXTRA.assign(weight=1.0)), fit(
        params=dict(PARAMS, epochs=0), extra=EXTRA.assign(weight=1.0))
    losses = [TwoTower._epoch(b, epoch) for epoch in range(2)]     # the same pairs, the old loop
    assert np.allclose([h["loss"] for h in a.history], losses, rtol=1e-4)
    assert all(torch.allclose(x, y, atol=1e-4) for x, y in zip(weights(a), weights(b)))


def test_later_events_change_nothing():
    inter = toy()[0]
    late = pd.DataFrame({"user_id": ["g0u0", "g1u3", "new"], "item_id": ["b1", "cold", "a0"],
                         "ts": [200, 201, 300], "label": 1})
    changed = pd.concat([inter.assign(label=inter["label"].where(inter["ts"] < 200, 0)), late],
                        ignore_index=True)
    a, b = fit(extra=EXTRA), fit(extra=EXTRA, inter=changed)
    for x in ("train_u", "train_i", "pair_hist", "pair_weight", "user_hist"):
        assert np.array_equal(getattr(a, x), getattr(b, x))
    assert same_weights(a, b) and np.array_equal(lists(a), lists(b))


@pytest.mark.parametrize("row, message", [
    (("g0u0", "b2", 200, 0.5), "before the cutoff"), (("g0u0", "b2", 50, 0.0), "weight above 0"),
    (("g0u0", "b2", 50, np.nan), "weight above 0"), (("g0u0", "x", 70, 0.5), "repeated"),
    (("g0u0", "a1", 70, 0.5), "also a like")])
def test_wrong_extra_pairs_stop(row, message):
    with pytest.raises(ValueError, match=message):
        fit(extra=pd.concat([EXTRA, pd.DataFrame([row], columns=EXTRA.columns)], ignore_index=True))


def test_no_checkpoints_with_extra_pairs(tmp_path):
    for kw in ({"ckpt_dir": tmp_path}, {"resume": True}, {"from_checkpoint": True}):
        with pytest.raises(ValueError, match="checkpoints"):
            fit(extra=EXTRA, **kw)
    assert not list(tmp_path.iterdir())
