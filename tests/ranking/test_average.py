"""Averaging several rankers (novarec.ranking.average) on toy data."""
import numpy as np
import pandas as pd
import pytest

from novarec.config import load_config
from novarec.ranking.average import average_candidates
from novarec.ranking.xgb_ranker import rerank_candidates, train_ranker
from tests.ranking.test_xgb_ranker import EXTRA, toy_table


class Fake:
    """A ranker whose score is one column of the table, changed by scale and shift."""
    def __init__(self, col, scale=1.0, shift=0.0):
        self.col, self.scale, self.shift = col, scale, shift

    def predict(self, X):
        return (X[self.col].to_numpy(np.float64) * self.scale + self.shift).astype(np.float32)


COLS = ["a", "b", "c"]


def small(**scores):
    """Two people with three products each."""
    t = pd.DataFrame({"user_id": ["u1"] * 3 + ["u2"] * 3, "item_id": list("pqrpqr"),
                      "rank": np.array([1, 2, 3] * 2, dtype=np.float32)})
    return t.assign(**{c: np.float32(scores.get(c, [0] * 6)) for c in COLS})


@pytest.fixture(scope="module")
def trained():
    table = toy_table()
    base = load_config()
    return table, [train_ranker(table, dict(base, seed=s), feature_cols=EXTRA)[0] for s in (1, 2, 3)]


def test_a_small_example_worked_out_by_hand():
    # u1: a = 1, 2, 3 -> -1.2247, 0, 1.2247 and b = 40, 10, 10 -> 1.4142, -0.7071, -0.7071
    #     average: p 0.0947, q -0.3536, r 0.2588, so r, p, q
    # u2: a = 5, 5, 5 -> 0, 0, 0 and b = 0, 0, 3 -> -0.7071, -0.7071, 1.4142
    #     average: p -0.3536, q -0.3536, r 0.7071, so r, p, q (p and q are a tie)
    t = small(a=[1, 2, 3, 5, 5, 5], b=[40, 10, 10, 0, 0, 3])
    out = average_candidates([Fake("a"), Fake("b")], t, COLS)
    assert out["user_id"].tolist() == ["u1"] * 3 + ["u2"] * 3
    assert out["item_id"].tolist() == list("rpqrpq")
    assert out["tt_rank"].tolist() == [3, 1, 2, 3, 1, 2]
    assert out["ranker_rank"].tolist() == [1, 2, 3, 1, 2, 3]
    assert np.allclose(out["ranker_score"], [0.2588, 0.0947, -0.3536, 0.7071, -0.3536, -0.3536],
                       atol=1e-4)


def test_one_ranker_gives_the_order_of_rerank_candidates(trained):
    table, rankers = trained
    for r in rankers:
        want, got = rerank_candidates(r, table, EXTRA), average_candidates([r], table, EXTRA)
        assert got.dtypes.to_dict() == want.dtypes.to_dict() and list(got) == list(want)
        same = ["user_id", "item_id", "tt_rank", "ranker_rank"]
        pd.testing.assert_frame_equal(got[same], want[same])


def test_scale_and_shift_change_nothing():
    rng = np.random.default_rng(0)
    t = toy_table().assign(**{c: rng.normal(size=480).astype(np.float32) for c in COLS})
    want = average_candidates([Fake("a"), Fake("b")], t, COLS)
    assert (want["tt_rank"] != want["ranker_rank"]).any()
    for changed in (Fake("a", scale=10), Fake("a", shift=5), Fake("a", scale=10, shift=-3)):
        got = average_candidates([changed, Fake("b")], t, COLS)
        assert got["item_id"].tolist() == want["item_id"].tolist()
        assert np.allclose(got["ranker_score"], want["ranker_score"], atol=1e-5)


def test_order_of_rankers_and_rows_and_other_people_change_nothing(trained):
    table, (a, b, c) = trained
    want = average_candidates([a, b, c], table, EXTRA)
    before = table.copy()
    for order in ([c, a, b], [b, c, a], [c, b, a]):
        pd.testing.assert_frame_equal(average_candidates(order, table, EXTRA), want, check_exact=True)
    shuffled = table.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(average_candidates([a, b, c], shuffled, EXTRA), want,
                                  check_exact=True)
    some = ["u03", "u17", "u39"]
    got = average_candidates([a, b, c], table[table["user_id"].isin(some)], EXTRA)
    pd.testing.assert_frame_equal(got, want[want["user_id"].isin(some)].reset_index(drop=True),
                                  check_exact=True)
    pd.testing.assert_frame_equal(table, before)                   # the input is not changed


@pytest.mark.parametrize("value", [0.0, 0.1, 0.3, 1e-7, 12345.678])
def test_a_ranker_with_equal_scores_has_no_influence(value):
    rng = np.random.default_rng(1)
    t = toy_table(users=6, n=100).assign(a=rng.normal(size=600).astype(np.float32),
                                         b=np.float32(value))
    alone = average_candidates([Fake("a")], t, ["a", "b"])
    both = average_candidates([Fake("a"), Fake("b")], t, ["a", "b"])
    assert both["item_id"].tolist() == alone["item_id"].tolist()
    assert np.allclose(both["ranker_score"], alone["ranker_score"] / 2, atol=1e-6)
    only = average_candidates([Fake("b")], t, ["a", "b"])          # everything is a tie
    assert (only["ranker_score"] == 0).all() and (only["tt_rank"] == only["ranker_rank"]).all()


def test_ties_keep_the_two_tower_order_for_every_ranker_order():
    # p, q and r get the same three numbers, each from another ranker: a tie whatever is added first
    t = small(a=[1, 2, 4] * 2, b=[2, 4, 1] * 2, c=[4, 1, 2] * 2)
    t = t.iloc[[2, 0, 1, 5, 4, 3]]
    for order in ("abc", "cab", "bca", "cba"):
        out = average_candidates([Fake(c) for c in order], t, COLS)
        assert out["item_id"].tolist() == list("pqrpqr")


def test_no_ranker_is_an_error():
    with pytest.raises(ValueError, match="at least one"):
        average_candidates([], small(), COLS)
