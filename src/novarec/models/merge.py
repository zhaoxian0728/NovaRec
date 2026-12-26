"""Merge two recommendation lists per user into one list of the same length."""
from __future__ import annotations

import numpy as np


def _merge_row(primary: list, secondary: list, n: int, n_second: int) -> list:
    """One user's merged list, without padding. Inputs are best first, without -1."""
    out = primary[:n - n_second]
    taken = set(out)

    def add(source: list, limit: int) -> None:
        """Append unused items from source, in order, until `limit` were added."""
        for item in source:
            if limit <= 0:
                return
            if item not in taken:
                out.append(item)
                taken.add(item)
                limit -= 1

    add(secondary, n_second)
    add(primary, n - len(out))        # secondary ran out: more of primary
    add(secondary, n - len(out))      # primary ran out too early: more of secondary
    return out


def merge_lists(primary, secondary, n: int, share: float) -> np.ndarray:
    """Return an [n_users, n] array of item indices, with round(n * share) from `secondary`.

    primary, secondary: [n_users, >= n] item indices, best first, padded with -1, no repeats.
    The primary items come first, then the secondary items that are not already in the list. If one
    list runs out, the other fills the gap; -1 only if both run out. Never a repeat in a row.
    share = 0 returns exactly the first n columns of `primary`, padding included.
    """
    primary, secondary = np.asarray(primary), np.asarray(secondary)
    if not 0 <= share <= 1:
        raise ValueError(f"share must be between 0 and 1, got {share}")
    for name, a in (("primary", primary), ("secondary", secondary)):
        if a.ndim != 2 or a.shape[1] < n:
            raise ValueError(f"{name} must be [n_users, at least {n}] to build a list of {n}, "
                             f"got shape {a.shape}")
    if len(primary) != len(secondary):
        raise ValueError(f"both lists need the same users: {len(primary)} vs {len(secondary)} rows")
    if share == 0:
        return primary[:, :n].copy()
    n_second = round(n * share)
    out = np.full((len(primary), n), -1, dtype=np.int64)
    for j, (p, s) in enumerate(zip(primary, secondary)):
        row = _merge_row(p[p >= 0].tolist(), s[s >= 0].tolist(), n, n_second)
        out[j, :len(row)] = row
    return out
