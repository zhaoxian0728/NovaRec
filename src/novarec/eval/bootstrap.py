"""Bootstrap confidence intervals. We resample USERS (with replacement), 1000 times.

Plain words: if we had drawn a different set of users, the average score would be a bit
different. Re-drawing users many times shows how much the average wobbles; the 2.5th and
97.5th percentiles of those averages are the 95% confidence interval (CI).
"""
import numpy as np

_CHUNK = 100  # resamples per block: keeps the index matrix small (100 x n_users)


def _resampled_means(values: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n bootstrap means of `values` (1-D, no NaN). `values` may be 2-D [m, c]: one set of
    user indices is drawn per resample and applied to every column (used for paired diffs)."""
    m = len(values)
    out = np.empty(n)
    for s in range(0, n, _CHUNK):
        b = min(_CHUNK, n - s)
        idx = rng.integers(0, m, size=(b, m))     # b resamples of m user indices
        out[s:s + b] = values[idx].mean(axis=1)
    return out


def _percentiles(means: np.ndarray, level: float) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [a, 1.0 - a])
    return float(lo), float(hi)


def bootstrap_ci(per_user_scores: np.ndarray, n: int = 1000, level: float = 0.95, seed: int = 0):
    """Return (mean, lo, hi). NaN users are ignored. All-NaN input gives NaNs."""
    x = np.asarray(per_user_scores, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = _percentiles(_resampled_means(x, n, np.random.default_rng(seed)), level)
    return float(x.mean()), lo, hi


def paired_bootstrap_diff(scores_a: np.ndarray, scores_b: np.ndarray, n: int = 1000,
                          level: float = 0.95, seed: int = 0):
    """Same users, same order, for both models. Return (mean_diff, lo, hi) for A minus B.

    Each resample draws ONE set of users and uses it for both models, so the CI is on the
    difference. Users that are NaN in either array are skipped.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"paired bootstrap needs the same users: {a.shape} vs {b.shape}")
    ok = ~(np.isnan(a) | np.isnan(b))
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    d = (a - b)[ok]   # mean of the per-user differences == difference of the means
    lo, hi = _percentiles(_resampled_means(d, n, np.random.default_rng(seed)), level)
    return float(d.mean()), lo, hi
