import numpy as np

from novarec.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff


def test_paired_diff_detects_clear_gain():
    rng = np.random.default_rng(0)
    b = rng.random(500)
    a = b + 0.2
    mean, lo, hi = paired_bootstrap_diff(a, b, n=200)
    assert lo > 0 and mean == np.float64(mean) and hi >= lo


def test_ci_contains_mean_and_ignores_nan():
    rng = np.random.default_rng(1)
    x = rng.random(300)
    mean, lo, hi = bootstrap_ci(np.concatenate([x, [np.nan] * 50]), n=200)
    assert mean == np.float64(x.mean()) and lo < mean < hi


def test_same_seed_same_ci_and_different_seed_differs():
    x = np.random.default_rng(2).random(200)
    assert bootstrap_ci(x, n=200, seed=5) == bootstrap_ci(x, n=200, seed=5)
    assert bootstrap_ci(x, n=200, seed=5) != bootstrap_ci(x, n=200, seed=6)
    a, b = x, x[::-1]
    assert paired_bootstrap_diff(a, b, n=100, seed=3) == paired_bootstrap_diff(a, b, n=100, seed=3)


def test_identical_models_ci_includes_zero_and_nan_users_skipped():
    x = np.random.default_rng(3).random(200)
    a, b = x.copy(), x.copy()
    a[0] = np.nan                       # NaN in either array -> user skipped
    b[1] = np.nan
    mean, lo, hi = paired_bootstrap_diff(a, b, n=100)
    assert lo <= 0 <= hi and mean == 0


def test_all_nan_gives_nan():
    assert np.isnan(bootstrap_ci(np.array([np.nan, np.nan]))[0])
