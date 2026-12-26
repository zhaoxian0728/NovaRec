import numpy as np
import pytest

from novarec.models.merge import merge_lists


def one(primary, secondary, n, share):
    out = merge_lists(np.array([primary]), np.array([secondary]), n, share)
    assert out.shape == (1, n)
    real = out[0][out[0] >= 0]
    assert len(set(real)) == len(real)                             # never a duplicate
    return out[0].tolist()


def test_exact_counts_per_source():
    assert one([1, 2, 3, 4], [11, 12, 13, 14], 4, 0.25) == [1, 2, 3, 11]
    assert one([1, 2, 3, 4], [11, 12, 13, 14], 4, 0.5) == [1, 2, 11, 12]
    assert one([1, 2, 3, 4], [11, 12, 13, 14], 4, 1.0) == [11, 12, 13, 14]


def test_overlap_is_skipped_but_the_count_is_kept():
    # 2 and 1 are already taken, so the next two new secondary items are used.
    assert one([1, 2, 3, 4], [2, 11, 1, 12], 4, 0.5) == [1, 2, 11, 12]
    # 3 was not taken yet: it counts as a secondary item.
    assert one([1, 2, 3, 4], [3, 11, 12, 13], 4, 0.5) == [1, 2, 3, 11]


def test_secondary_runs_out_primary_fills():
    assert one([1, 2, 3, 4], [11, -1, -1, -1], 4, 0.5) == [1, 2, 11, 3]
    assert one([1, 2, 3, 4], [3, -1, -1, -1], 4, 0.5) == [1, 2, 3, 4]    # 3 is not repeated
    assert one([1, 2, 3, 4], [-1, -1, -1, -1], 4, 0.5) == [1, 2, 3, 4]


def test_primary_runs_out_secondary_fills():
    assert one([1, -1, -1, -1], [11, 12, 13, 14], 4, 0.5) == [1, 11, 12, 13]


def test_padding_only_if_both_run_out():
    assert one([1, 2, -1, -1], [2, 11, -1, -1], 4, 0.5) == [1, 2, 11, -1]
    assert one([-1, -1], [-1, -1], 2, 0.5) == [-1, -1]


def test_share_zero_is_exactly_primary():
    p = np.array([[5, 4, 3, 2], [7, -1, -1, -1]])
    s = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
    out = merge_lists(p, s, 3, 0.0)
    assert np.array_equal(out, p[:, :3])                           # padding stays, nothing added
    out[0, 0] = 99
    assert p[0, 0] == 5                                            # a copy, not a view


def test_several_users_and_wider_inputs():
    p = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    s = np.array([[11, 12, 13, 14, 15], [7, 6, 21, 22, 23]])
    assert merge_lists(p, s, 4, 0.5).tolist() == [[1, 2, 11, 12], [6, 7, 21, 22]]


def test_bad_input_is_rejected():
    ok, short = np.ones((2, 4), dtype=int), np.ones((2, 3), dtype=int)
    with pytest.raises(ValueError, match="primary must be"):
        merge_lists(short, ok, 4, 0.5)
    with pytest.raises(ValueError, match="secondary must be"):
        merge_lists(ok, short, 4, 0.0)
    with pytest.raises(ValueError, match="same users"):
        merge_lists(ok, ok[:1], 4, 0.5)
    with pytest.raises(ValueError, match="share"):
        merge_lists(ok, ok, 4, 1.5)
