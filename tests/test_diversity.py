"""Diversity metrics on toy vectors with hand-computed answers."""
import numpy as np

from novarec.eval import diversity as dv


def test_identical_vectors_zero_and_orthogonal_one():
    assert dv.intra_list_diversity(np.array([[2.0, 0], [3.0, 0], [1.0, 0]])) == np.float64(0)
    assert abs(dv.intra_list_diversity(np.eye(3)) - 1.0) < 1e-12
    assert np.isnan(dv.intra_list_diversity(np.eye(3)[:1]))


def test_beyond_accuracy_matches_hand_counts(tmp_path):
    d = tmp_path / "T1"
    d.mkdir()
    np.save(d / "content.npy", np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32))
    np.savez(d / "categories.npz", top=np.zeros(4, np.int32), leaf=np.array([1, 1, 2, 0]))
    recs = np.full((3, 10), -1)
    recs[0, :2] = [0, 1]          # identical vectors, same leaf     -> diversity 0, 1 leaf
    recs[1, :3] = [0, 2, 3]       # orthogonal vectors, leaves 1,2,(unknown) -> diversity 1, 2 leaves
    recs[2, :1] = [3]             # one valid item -> diversity NaN (skipped)
    cold = np.array([False, False, True, False])
    out = dv.beyond_accuracy(recs, "T1", cold, catalog_size=5, features_dir=tmp_path)
    assert out["diversity"] == np.float64(0.5)          # (0 + 1) / 2, NaN user skipped
    assert out["distinct_leaf"] == np.float64(1.0)      # (1 + 2 + 0) / 3
    # per user: 0/2, 1/3, 0/1 -> mean 1/9 (item 2 is the only cold one)
    assert abs(out["cold_share"] - 1 / 9) < 1e-12
    assert out["coverage"] == np.float64(0.8)           # items 0,1,2,3 of 5


def test_padding_only_gives_nan_cold_share():
    assert np.isnan(dv.cold_share(np.full((2, 10), -1), np.array([True]), 10))


def test_cold_share_is_per_user_not_pooled():
    cold = np.array([False, True, False, False, False])
    recs = np.full((3, 10), -1)
    recs[0, :2] = [1, 0]            # 1 cold of 2 valid  -> 0.5
    recs[1, :4] = [1, 0, 2, 3]      # 1 cold of 4 valid  -> 0.25
    # user 2 has only padding -> NaN, skipped
    assert abs(dv.cold_share(recs, cold, 10) - 0.375) < 1e-12   # pooled would be 2/6 = 0.333
