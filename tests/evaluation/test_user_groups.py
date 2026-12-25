import numpy as np
import pytest

from novarec.eval.user_groups import choose_and_check_groups

USERS = [f"u{j:03d}" for j in range(101)]


def chosen(users, **kw):
    a = {"frac": 0.5, "seed": 42, **kw}
    choose, _ = choose_and_check_groups(users, **a)
    return {u for u, c in zip(users, choose) if c}


def test_no_overlap_and_full_cover():
    choose, check = choose_and_check_groups(USERS, 0.3, 42)
    assert choose.dtype == bool and check.dtype == bool
    assert not (choose & check).any() and (choose | check).all()
    assert choose.sum() == 30                                      # round(0.3 * 101)


def test_input_order_does_not_matter():
    shuffled = list(np.random.default_rng(1).permutation(USERS))
    assert shuffled != USERS
    assert chosen(shuffled) == chosen(USERS)


def test_seed_matters_and_is_repeatable():
    assert chosen(USERS) == chosen(USERS)
    assert chosen(USERS, seed=1) != chosen(USERS, seed=2)


def test_edge_fractions_and_bad_input():
    assert chosen(USERS, frac=0) == set() and chosen(USERS, frac=1) == set(USERS)
    with pytest.raises(ValueError, match="more than once"):
        choose_and_check_groups(["a", "b", "a"], 0.5, 42)
    with pytest.raises(ValueError, match="frac"):
        choose_and_check_groups(USERS, 1.5, 42)
