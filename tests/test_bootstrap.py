import numpy as np

from novarec.eval.bootstrap import paired_bootstrap_diff


def test_paired_diff_detects_clear_gain():
    rng = np.random.default_rng(0)
    b = rng.random(500)
    a = b + 0.2
    mean, lo, hi = paired_bootstrap_diff(a, b, n=200)
    assert lo > 0 and mean == np.float64(mean) and hi >= lo
