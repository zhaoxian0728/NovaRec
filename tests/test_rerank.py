"""Day 8a: MMR (one user + batch), full_order, apply_rules and the lambda/rules choice (toy)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from novarec.rerank.mmr import apply_rules, full_order, mmr, mmr_batch

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("run_rerank", scripts / "run_rerank.py")
rk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rk)


def random_lists(n=120, m=30, n_items=200, d=8, seed=0):
    """Sorted scores, item rows with -1 padding at the end, content with zero/duplicate rows."""
    rng = np.random.default_rng(seed)
    content = rng.normal(size=(n_items, d)).astype(np.float32)
    content[:10] = 0.0                                  # empty-text items
    content[10:20] = content[20]                        # identical items -> exact cosine ties
    idx = np.stack([rng.choice(n_items, m, replace=False) for _ in range(n)])
    scores = -np.sort(-rng.random((n, m)), axis=1).astype(np.float32)
    scores[::9] = 0.5                                   # every 9th user: all scores equal
    scores[1::9, :5] = scores[1::9, :1]                 # ties at the top
    for u in range(0, n, 5):
        cut = int(rng.integers(1, m))
        idx[u, cut:] = -1
        scores[u, cut:] = np.nan
    return scores, idx, content


# ---------------------------------------------------------------------- MMR
@pytest.mark.parametrize("lam", [0.0, 0.3, 0.7, 0.85, 1.0])
@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_batch_matches_one_user(lam, chunk):
    scores, idx, content = random_lists()
    got = mmr_batch(scores, idx, content, k=10, lam=lam, chunk=chunk)
    for u in range(len(idx)):
        v = idx[u] >= 0
        ref = mmr(scores[u, v], content[idx[u, v]], k=10, lam=lam)
        assert np.array_equal(got[u][got[u] >= 0], ref), u
        assert (got[u] == -1).sum() == max(0, 10 - v.sum())


def test_lambda_one_is_ranker_order_even_with_ties():
    scores, idx, content = random_lists()
    got = mmr_batch(scores, idx, content, k=10, lam=1.0)
    for u in range(len(idx)):
        n = min(10, int((idx[u] >= 0).sum()))
        assert list(got[u, :n]) == list(range(n))


def test_equal_scores_keep_order_and_give_zero_scaled_scores():
    content = np.eye(5, dtype=np.float32)               # all cosines 0: no diversity push
    assert list(mmr(np.full(5, 0.3), content, k=5, lam=0.7)) == [0, 1, 2, 3, 4]


def test_zero_vectors_have_cosine_zero():
    # items 1 and 2 are empty (zero vectors); item 3 is a copy of item 0
    content = np.array([[1, 0], [0, 0], [0, 0], [1, 0]], dtype=np.float32)
    scores = np.array([1.0, 0.9, 0.8, 0.95])
    out = mmr(scores, content, k=4, lam=0.5)
    assert list(out) == [0, 1, 2, 3]                    # the copy is pushed last, no NaN
    assert list(mmr_batch(scores[None], np.arange(4)[None], content, k=4, lam=0.5)[0]) == \
        [0, 1, 2, 3]


def test_full_order_keeps_every_item_once():
    scores, idx, content = random_lists()
    top = mmr_batch(scores, idx, content, k=10, lam=0.7)
    order = full_order(top, idx >= 0)
    for u in range(len(idx)):
        n = int((idx[u] >= 0).sum())
        assert sorted(order[u, :n]) == list(range(n)) and (order[u, n:] == -1).all()
        t = top[u][top[u] >= 0]
        assert list(order[u, :len(t)]) == list(t)
        assert list(order[u, len(t):n]) == sorted(set(range(n)) - set(t))   # rest: ranker order


# ---------------------------------------------------------------------- rules
def rules(order, leaf, cold=None, cap=2, k=4, cold_floor=True):
    cold = np.zeros(len(leaf), dtype=bool) if cold is None else np.asarray(cold)
    new, info = apply_rules(np.array(order), np.array(leaf), cold, cap=cap,
                            cold_floor=cold_floor, k=k)
    assert sorted(new) == sorted(order)                 # same items, none lost or repeated
    return list(new), info


def test_cap_normal_case():
    new, info = rules(range(8), [1, 1, 1, 2, 2, 2, 3, 3])
    assert new == [0, 1, 3, 4, 2, 5, 6, 7] and not info["filled"]


def test_cap_ignores_unknown_leaf():
    new, info = rules(range(6), [0, 0, 0, 0, 1, 1])
    assert new == [0, 1, 2, 3, 4, 5] and not info["filled"]


def test_cap_fills_from_skipped_items():
    new, info = rules(range(6), [1, 1, 1, 1, 1, 2])
    assert new == [0, 1, 5, 2, 3, 4] and info["filled"]    # 5 fits; 2 tops up slot 4
    new, info = rules(range(5), [1, 1, 1, 1, 1])
    assert new == [0, 1, 2, 3, 4] and info["filled"]


def test_cold_already_in_top_changes_nothing():
    cold = [0, 0, 1, 0, 0, 0, 1, 0]
    new, info = rules(range(8), [1, 2, 3, 4, 5, 6, 7, 8], cold)
    assert new == list(range(8)) and not info["cold_swapped"] and not info["cold_blocked"]


def test_cold_swapped_into_last_slot_by_best_ranker_score():
    order = [0, 1, 2, 3, 6, 4, 5, 7]                    # MMR order: 6 comes before 5
    cold = [0, 0, 0, 0, 0, 1, 1, 0]
    new, info = rules(order, [1, 2, 3, 4, 5, 6, 7, 8], cold)
    assert new == [0, 1, 2, 5, 3, 6, 4, 7] and info["cold_swapped"]   # 5 = better ranker score


def test_cold_blocked_by_cap_falls_back_or_changes_nothing():
    leaf = [1, 1, 2, 3, 5, 1, 4, 6]
    new, info = rules(range(8), leaf, [0, 0, 0, 0, 0, 1, 1, 0])
    assert new[:4] == [0, 1, 2, 6] and info["cold_swapped"]          # 5 breaks the cap; 6 fits
    new, info = rules(range(8), leaf, [0, 0, 0, 0, 0, 1, 0, 0])
    assert new == list(range(8)) and info["cold_blocked"] and not info["cold_swapped"]


def test_no_cold_item_in_list_changes_nothing():
    new, info = rules(range(8), [1, 2, 3, 4, 5, 6, 7, 8])
    assert new == list(range(8)) and info == {"filled": False, "cold_swapped": False,
                                              "cold_blocked": False}


def test_cold_floor_off():
    new, _ = rules(range(8), [1, 2, 3, 4, 5, 6, 7, 8], [0, 0, 0, 0, 0, 1, 0, 0],
                   cold_floor=False)
    assert new == list(range(8))


def test_stage_d_keeps_same_items():
    scores, idx, content = random_lists()
    _, order_c = rk.stage_c_order(scores, idx, content, 0.7, 10)
    valid = idx >= 0
    leaf = np.where(valid, np.clip(idx, 0, None) % 5, 0)
    cold = valid & (np.clip(idx, 0, None) % 7 == 0)
    order_d, counts, filled = rk.stage_d_order(order_c, leaf, cold, 3, True, 10)
    assert np.array_equal(np.sort(order_d, axis=1), np.sort(order_c, axis=1))
    assert counts["cold_swapped"] > 0 and len(filled) == len(idx)


# ---------------------------------------------------------------------- choice
def lam_rows(n07, d07, lo07, n085, d085, lo085):
    return [{"lam": 0.7, "ndcg": n07, "diversity": d07, "div_ci_lo": lo07},
            {"lam": 0.85, "ndcg": n085, "diversity": d085, "div_ci_lo": lo085},
            {"lam": 1.0, "ndcg": 1.0, "diversity": 0.5, "div_ci_lo": 0.0}]


def test_lambda_rule_both_qualify_picks_more_diverse():
    lam, rows = rk.choose_lambda(lam_rows(0.98, 0.62, 0.01, 0.99, 0.58, 0.01), 1.0)
    assert lam == 0.7 and [r["qualifies"] for r in rows] == [True, True, False]


def test_lambda_rule_one_qualifies():
    lam, rows = rk.choose_lambda(lam_rows(0.97, 0.62, 0.01, 0.99, 0.58, 0.01), 1.0)
    assert lam == 0.85 and [r["qualifies"] for r in rows] == [False, True, False]


def test_lambda_rule_none_qualifies_gives_mmr_off():
    lam, rows = rk.choose_lambda(lam_rows(0.97, 0.62, 0.01, 0.99, 0.58, 0.0), 1.0)
    assert lam == 1.0 and not any(r["qualifies"] for r in rows)


def test_rules_choice():
    assert rk.choose_rules(0.98, 1.0) and not rk.choose_rules(0.979, 1.0)
