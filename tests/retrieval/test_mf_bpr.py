"""MF+BPR on toy data (CPU, no real files)."""
import numpy as np
import pandas as pd
import pytest
import torch

from novarec.models.mf_bpr import MFBPR

CUT = {"T0": 100, "T1": 200, "T2": 300, "window_end": 400}
A = [f"a{n}" for n in range(4)]
B = [f"b{n}" for n in range(4)]
IDS = A + B + ["x", "cold"]          # x: known before C but never liked; cold: first_ts >= C
INDEX = {i: n for n, i in enumerate(IDS)}
PARAMS = {"dim": 8, "lr": 0.05, "weight_decay": 0.0, "epochs": 5, "batch_size": 16, "patience": 2}


def toy():
    rows = []
    for g, group in enumerate((A, B)):            # group-0 users like a*, group-1 users like b*
        for n in range(8):
            u = f"g{g}u{n}"
            for j, item in enumerate(group):
                if j != n % 4:                      # each user likes 3 of the 4 group items
                    rows.append({"user_id": u, "item_id": item, "ts": 10 + n + j, "label": 1})
    rows.append({"user_id": "lowonly", "item_id": "a0", "ts": 50, "label": 0})
    rows.append({"user_id": "g0u0", "item_id": "x", "ts": 60, "label": 0})       # seen, not liked
    rows.append({"user_id": "g0u0", "item_id": "b0", "ts": 250, "label": 1})     # after C: unused
    items = pd.DataFrame({"item_id": IDS, "first_ts": [5] * 9 + [210], "has_meta": [True] * 10})
    seen = {u: set(g["item_id"]) for u, g in pd.DataFrame(rows).query("ts < 200").groupby("user_id")}
    return pd.DataFrame(rows), items, seen


def fit(params=PARAMS, **kw):
    inter, items, seen = toy()
    m = MFBPR().fit(inter, items, cutoffs=CUT, window="T1", item_index=INDEX, params=params,
                    seed=0, device="cpu", verbose=False, **kw)
    return m, seen


def weights(m):
    return [p.detach().clone() for p in m.model.parameters()]


def names(row):
    inv = {v: k for k, v in INDEX.items()}
    return [inv[i] if i >= 0 else None for i in row]


def test_loss_decreases():
    m, _ = fit()
    losses = [h["loss"] for h in m.history]
    assert len(losses) == 5 and losses[-1] < losses[0]


def test_after_cutoff_positive_not_used_for_training():
    m, _ = fit()
    assert len(m.train_u) == 16 * 3 and not m.trained[INDEX["x"]]


def test_recommend_seen_untrained_and_padding():
    m, seen = fit()
    rec = m.recommend(["g0u0", "g1u1", "lowonly", "nobody"], 10, seen)
    r0 = names(rec[0])
    assert not set(r0) & seen["g0u0"]                         # a1, a2, a3, x never returned
    assert r0[0] == "a0"                                       # its own group's unseen item first
    # untrained items (x, cold) come after every trained item
    r1 = names(rec[1])
    trained_pos = [p for p, n in enumerate(r1) if n not in ("x", "cold", None)]
    untrained_pos = [p for p, n in enumerate(r1) if n in ("x", "cold")]
    assert untrained_pos and max(trained_pos) < min(untrained_pos)
    assert (rec[2] == -1).all() and (rec[3] == -1).all()     # no positive before C / unknown


def test_same_seed_same_result():
    m1, seen = fit()
    m2, _ = fit()
    assert all(torch.equal(a, b) for a, b in zip(weights(m1), weights(m2)))
    users = ["g0u1", "g1u2"]
    assert np.array_equal(m1.recommend(users, 5, seen), m2.recommend(users, 5, seen))


def test_checkpoint_resume_equals_uninterrupted(tmp_path):
    full, _ = fit(dict(PARAMS, epochs=4))
    fit(dict(PARAMS, epochs=2), ckpt_dir=tmp_path)                       # "interrupted" run
    resumed, _ = fit(dict(PARAMS, epochs=4), ckpt_dir=tmp_path, resume=True)
    assert [h["epoch"] for h in resumed.history] == [1, 2, 3, 4]
    assert all(torch.equal(a, b) for a, b in zip(weights(full), weights(resumed)))
    assert (tmp_path / "mf.pt").exists() and (tmp_path / "mf_last.pt").exists()


def test_early_stopping_keeps_best(tmp_path):
    scores = iter([0.1, 0.5, 0.4, 0.3, 0.2])
    best = {}

    def eval_fn(model):
        s = next(scores)
        if s == 0.5:
            best["w"] = weights(model)
        return s

    m, _ = fit(ckpt_dir=tmp_path, eval_fn=eval_fn)
    assert len(m.history) == 4                                # epoch 2 best, 2 epochs no gain
    assert m.best_epoch == 1
    assert all(torch.equal(a, b) for a, b in zip(best["w"], weights(m)))
    saved = torch.load(tmp_path / "mf.pt", weights_only=False)
    assert saved["epoch"] == 1


def test_resume_refuses_other_settings(tmp_path):
    fit(dict(PARAMS, epochs=1), ckpt_dir=tmp_path)
    with pytest.raises(ValueError, match="different data/settings"):
        fit(dict(PARAMS, dim=4), ckpt_dir=tmp_path, resume=True)
