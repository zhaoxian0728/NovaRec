"""Average several rankers into one ranking.

Plain words
-----------
* The seed (the number that starts the random choices in training) moves a ranker's results. Averaging
  rankers that differ only in their seed is like asking ten judges instead of one: the luck of each
  one mostly cancels out.
* standardize = subtract the mean of a person's scores and divide by their standard deviation.
  Rankers with more trees give larger scores. Without this step they would count more.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from novarec.ranking.features import FEATURE_COLS


def _standardize(score: np.ndarray, person: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Scores per person with mean 0 and standard deviation 1; all 0 if they are all equal.

    person: code 0, 1, 2, ... of each row, sorted. start: the first row of each person."""
    n = np.bincount(person)
    diff = score - (np.bincount(person, weights=score) / n)[person]
    std = np.sqrt(np.bincount(person, weights=diff ** 2) / n)
    # Rounding can make the std of equal numbers slightly larger than 0, so compare the numbers.
    equal = np.maximum.reduceat(score, start) == np.minimum.reduceat(score, start)
    return np.where(equal[person], 0.0, diff / np.where(equal, 1.0, std)[person])


def average_candidates(rankers, table: pd.DataFrame, feature_cols=FEATURE_COLS) -> pd.DataFrame:
    """Sort each person's candidates by the average standardized score of `rankers` (high first).

    rankers: a list of rankers that all use feature_cols. Ties keep the Two-Tower order. Returns the
    same columns and rows as rerank_candidates; ranker_score is the average. Each person is handled
    alone, so other people in the table change nothing. The order of the rankers changes nothing.
    """
    rankers = list(rankers)
    if not rankers:
        raise ValueError("average_candidates needs at least one ranker")
    person = pd.factorize(table["user_id"], sort=True)[0]
    order = np.lexsort((table["rank"].to_numpy(), person))
    t, person = table.iloc[order], person[order]
    X, start = t[list(feature_cols)], np.flatnonzero(np.diff(person, prepend=-1))

    scores = np.column_stack([
        _standardize(np.asarray(r.predict(X), dtype=np.float64), person, start) for r in rankers])
    # Adding numbers in another order can change the last digit, so always add from low to high.
    score = np.sort(scores, axis=1).sum(axis=1) / len(rankers)

    out = pd.DataFrame({"user_id": t["user_id"].to_numpy(), "item_id": t["item_id"].to_numpy(),
                        "tt_rank": t["rank"].to_numpy().astype(np.int32),
                        "ranker_score": score.astype(np.float32)})
    out = out.iloc[np.lexsort((out["tt_rank"].to_numpy(), -score, person))].reset_index(drop=True)
    out["ranker_rank"] = (out.groupby("user_id", sort=False).cumcount() + 1).astype(np.int32)
    return out
