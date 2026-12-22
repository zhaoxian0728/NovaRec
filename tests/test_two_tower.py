"""Hybrid Two-Tower on toy data (CPU, no real files)."""
import numpy as np
import pandas as pd
import pytest
import torch

from novarec.models.two_tower import TwoTower, pair_history

CUT = {"T0": 100, "T1": 200, "T2": 300, "window_end": 400}
A = [f"a{n}" for n in range(4)]
B = [f"b{n}" for n in range(4)]
IDS = A + B + ["x", "cold"]          # x: known before C but never liked; cold: first_ts >= C
INDEX = {i: n for n, i in enumerate(IDS)}
rng = np.random.default_rng(0)
CONTENT = np.vstack([np.r_[1, 0, 0.1 * rng.normal(size=2)] for _ in A]
                    + [np.r_[0, 1, 0.1 * rng.normal(size=2)] for _ in B]
                    + [[1, 0, 0, 0.1], [0, 1, 0.1, 0]]).astype(np.float32)
LEAF = np.array([1] * 4 + [2] * 4 + [1, 2])
PARAMS = {"dim": 8, "hidden": 16, "id_dropout": 0.3, "tau": 0.2, "logq": True,
          "use_id": True, "use_content": True, "lr": 0.01, "weight_decay": 0.0, "epochs": 5,
          "batch_size": 8, "patience": 2}


def toy():
    rows = []
    for g, group in enumerate((A, B)):            # group-0 users like a*, group-1 users like b*
        for n in range(8):
            for j, item in enumerate(group):
                if j != n % 4:
                    rows.append({"user_id": f"g{g}u{n}", "item_id": item, "ts": 10 * j + n,
                                 "label": 1})
    rows += [{"user_id": "lowonly", "item_id": "a0", "ts": 50, "label": 0},
             {"user_id": "g0u0", "item_id": "x", "ts": 60, "label": 0},      # seen, not liked
             {"user_id": "g0u0", "item_id": "b0", "ts": 250, "label": 1}]    # after C: unused
    items = pd.DataFrame({"item_id": IDS, "first_ts": [5] * 9 + [210], "has_meta": [True] * 10})
    inter = pd.DataFrame(rows)
    seen = {u: set(g["item_id"]) for u, g in inter.query("ts < 200").groupby("user_id")}
    return inter, items, seen


def fit(params=PARAMS, **kw):
    inter, items, seen = toy()
    m = TwoTower().fit(inter, items, cutoffs=CUT, window="T1", item_index=INDEX, params=params,
                       seed=0, content=CONTENT, leaf=LEAF, device="cpu", verbose=False, **kw)
    return m, seen


def weights(m):
    return [p.detach().clone() for p in m.model.parameters()]


def names(row):
    inv = {v: k for k, v in INDEX.items()}
    return [inv[i] if i >= 0 else None for i in row]


def test_shapes_norms_and_untrained_vector():
    m, _ = fit()
    Z = m.item_embeddings()
    assert Z.shape == (m.n_catalog, 8) == (10, 8)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-5)
    assert np.isfinite(Z[m.col_of_item[INDEX["cold"]]]).all()
    assert m.n_untrained == 2                                   # x and cold
    zu = m.user_embedding("g0u1")
    assert zu.shape == (8,) and np.isclose(np.linalg.norm(zu), 1, atol=1e-5)
    assert m.user_embedding("lowonly") is None


def test_id_dropout_rate():
    m, _ = fit(dict(PARAMS, epochs=1))
    g = torch.Generator().manual_seed(1)
    m.model.train()
    assert abs(m.id_dropout_mask(100_000, g).float().mean().item() - 0.3) < 0.01
    m.model.eval()
    assert not m.id_dropout_mask(100_000, g).any()


def test_loss_decreases_and_same_seed_same_result():
    m1, seen = fit()
    m2, _ = fit()
    losses = [h["loss"] for h in m1.history]
    assert len(losses) == 5 and losses[-1] < losses[0]
    assert all(torch.equal(a, b) for a, b in zip(weights(m1), weights(m2)))
    users = ["g0u1", "g1u2"]
    assert np.array_equal(m1.recommend(users, 5, seen), m2.recommend(users, 5, seen))


def test_history_rule_strictly_earlier_never_target():
    content = np.eye(4, dtype=np.float32)                       # item k = unit vector k
    u = np.array([0, 0, 0, 0, 1])
    ts = np.array([10, 20, 20, 30, 5])
    item = np.array([0, 1, 2, 3, 0])
    ph, uh = pair_history(u, ts, item, content)
    assert (ph[0] == 0).all()                                   # first pair: no history
    assert np.allclose(ph[1], content[0]) and np.allclose(ph[2], content[0])  # same ts excluded
    assert np.allclose(ph[3], content[:3].mean(0))              # 10, 20, 20 but not itself
    assert (ph[4] == 0).all()
    for j in range(4):
        assert ph[j][item[j]] == 0                              # target never in its own history
    assert np.allclose(uh[0], content.mean(0)) and np.allclose(uh[1], content[0])


def test_history_rule_in_fit_matches_brute_force():
    """Every training pair's history = mean content of that user's positives strictly earlier
    (from the raw data), so the pair's own item and anything at/after C never contribute."""
    m, _ = fit(dict(PARAMS, epochs=1))
    inter, _, _ = toy()
    pos = inter[(inter["label"] == 1) & (inter["ts"] < CUT["T1"])]
    for j in range(len(m.train_u)):
        user, item = m.users[m.train_u[j]], m.train_i[j]
        t = pos[(pos["user_id"] == user) & (pos["item_id"].map(INDEX) == item)]["ts"].min()
        earlier = pos[(pos["user_id"] == user) & (pos["ts"] < t)]["item_id"].map(INDEX)
        assert item not in set(earlier)
        expect = CONTENT[earlier.to_numpy()].mean(0) if len(earlier) else np.zeros(4)
        assert np.allclose(m.pair_hist[j], expect, atol=1e-6)


def test_recommend_seen_and_padding():
    m, seen = fit()
    rec = m.recommend(["g0u0", "g1u1", "lowonly", "nobody"], 10, seen)
    assert not set(names(rec[0])) & seen["g0u0"]
    assert "cold" in names(rec[0])                              # untrained items still scored
    assert (rec[2] == -1).all() and (rec[3] == -1).all()
    assert np.array_equal(rec, m.recommend(["g0u0", "g1u1", "lowonly", "nobody"], 10, seen,
                                           chunk_size=1))


def test_resume_equals_uninterrupted(tmp_path):
    full, _ = fit(dict(PARAMS, epochs=4))
    fit(dict(PARAMS, epochs=2), ckpt_dir=tmp_path)
    resumed, _ = fit(dict(PARAMS, epochs=4), ckpt_dir=tmp_path, resume=True)
    assert [h["epoch"] for h in resumed.history] == [1, 2, 3, 4]
    assert all(torch.equal(a, b) for a, b in zip(weights(full), weights(resumed)))
    assert (tmp_path / "two_tower_T1.pt").exists() and (tmp_path / "two_tower_T1_last.pt").exists()
    loaded, _ = fit(dict(PARAMS, epochs=4), ckpt_dir=tmp_path, from_checkpoint=True)
    assert all(torch.equal(a, b) for a, b in zip(weights(full), weights(loaded)))


def test_resume_refuses_other_settings(tmp_path):
    fit(dict(PARAMS, epochs=1), ckpt_dir=tmp_path)
    with pytest.raises(ValueError, match="different data/settings"):
        fit(dict(PARAMS, id_dropout=0.5), ckpt_dir=tmp_path, resume=True)


@pytest.mark.parametrize("change", [{"logq": False}, {"logq": True}, {"use_id": False},
                                    {"use_content": False}])
def test_variants_train(change):
    m, seen = fit(dict(PARAMS, epochs=2, **change))
    assert all(np.isfinite(h["loss"]) for h in m.history)
    assert m.recommend(["g0u1"], 3, seen).shape == (1, 3)


def test_both_switches_off_refused():
    with pytest.raises(ValueError):
        fit(dict(PARAMS, use_id=False, use_content=False))
