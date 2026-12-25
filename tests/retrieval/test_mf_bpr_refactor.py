"""Safety net for refactoring MF+BPR: the numbers below were produced by the MF code as committed
in 809a297 (before the torch_base refactor), on the toy data of test_mf_bpr.py, seed 0, 3 epochs, CPU.

If a refactor changes any of them, MF behaviour changed. Recs must match exactly; losses and weight
checksums use a tiny relative tolerance (1e-6) only to absorb other CPUs / math libraries.
tests/fixtures/mf_v1/ holds mf.pt / mf_last.pt written by that same code (checkpoint format v1).
"""
import inspect
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from novarec.models.mf_bpr import MFBPR
from tests.retrieval.test_mf_bpr import PARAMS, fit

P = dict(PARAMS, epochs=3)
USERS = ["g0u0", "g0u1", "g1u1", "g1u2", "lowonly", "nobody"]
FIXTURE = Path(__file__).parent / "fixtures" / "mf_v1"

LOSSES = [0.6931192278862, 0.6806855797767639, 0.6289334495862325]
CHECKSUMS = [(-1.906019089743495, 5.08121600439645),      # user embeddings: (sum, sum of squares)
             (0.47097314486745745, 3.044812575873233)]    # item embeddings
RECS = [[0, 5, 4, 6, 7, 9, -1, -1, -1, -1],
        [1, 5, 7, 4, 6, 8, 9, -1, -1, -1],
        [0, 2, 1, 5, 3, 8, 9, -1, -1, -1],
        [3, 2, 6, 1, 0, 8, 9, -1, -1, -1],
        [-1] * 10,
        [-1] * 10]
CKPT_KEYS = ['bad', 'best_epoch', 'best_score', 'best_state', 'done', 'epoch', 'history', 'meta',
             'model', 'opt', 'trained', 'users']
CKPT_META = {'n_users': 16, 'n_items': 10, 'n_pos': 48, 'cutoff': 200, 'seed': 0, 'dim': 8}


def checksums(m):
    return [(float(p.detach().double().sum()), float((p.detach().double() ** 2).sum()))
            for p in m.model.parameters()]


def fixture_copy(tmp_path):
    for f in ("mf.pt", "mf_last.pt"):
        shutil.copy(FIXTURE / f, tmp_path / f)
    return tmp_path


def test_training_matches_recorded_values():
    m, seen = fit(P)
    assert [h["loss"] for h in m.history] == pytest.approx(LOSSES, rel=1e-6)
    got = checksums(m)
    assert len(got) == len(CHECKSUMS)
    for g, e in zip(got, CHECKSUMS):
        assert g == pytest.approx(e, rel=1e-6)
    assert m.recommend(USERS, 10, seen).tolist() == RECS


def test_checkpoint_keys_unchanged(tmp_path):
    fit(P, ckpt_dir=tmp_path)
    for f in ("mf.pt", "mf_last.pt"):
        new = torch.load(tmp_path / f, weights_only=False)
        old = torch.load(FIXTURE / f, weights_only=False)
        assert sorted(new) == sorted(old) == CKPT_KEYS
        assert new["meta"] == old["meta"] == CKPT_META


def test_v1_checkpoint_loads_with_resume(tmp_path):
    """Today's way to reload a finished run: resume from mf_last.pt, no epoch left to train."""
    m, seen = fit(P, ckpt_dir=fixture_copy(tmp_path), resume=True)
    assert len(m.history) == 3                                   # nothing retrained
    assert m.recommend(USERS, 10, seen).tolist() == RECS


@pytest.mark.skipif("from_checkpoint" not in inspect.signature(MFBPR.fit).parameters,
                    reason="from_checkpoint not implemented yet (added with the refactor)")
def test_v1_checkpoint_loads_with_from_checkpoint(tmp_path):
    m, seen = fit(P, ckpt_dir=fixture_copy(tmp_path), from_checkpoint=True)
    assert m.recommend(USERS, 10, seen).tolist() == RECS
    assert np.array_equal(
        m.model.item.weight.detach().numpy(),
        torch.load(FIXTURE / "mf.pt", weights_only=False)["model"]["item.weight"].numpy())
