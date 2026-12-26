"""Split the validation users into two fixed groups for version 2.

Plain words: if we try many ideas on the same people, the best one may win partly by luck. So all
choices are made on one group ("choose"), and the other ("check") is left alone until the very end
of version 2, to see whether the choices also hold for people who did not influence them.
"""
from __future__ import annotations

import numpy as np


def choose_and_check_groups(user_ids, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (choose, check): two boolean masks in the order of user_ids.

    choose holds round(frac * n) users; check holds everyone else. Input order does not matter.
    The groups DO depend on which users are passed in, so always pass the full list of validation
    users and filter afterwards. Otherwise people could move from one group to the other.
    """
    if not 0 <= frac <= 1:
        raise ValueError(f"frac must be between 0 and 1, got {frac}")
    ids = np.array(list(user_ids), dtype=object)
    if len(set(ids)) != len(ids):
        raise ValueError("user_ids contains the same user more than once")
    by_id = np.array(sorted(range(len(ids)), key=lambda j: ids[j]), dtype=np.int64)
    shuffled = by_id[np.random.default_rng(seed).permutation(len(ids))]
    choose = np.zeros(len(ids), dtype=bool)
    choose[shuffled[:round(len(ids) * frac)]] = True
    return choose, ~choose
