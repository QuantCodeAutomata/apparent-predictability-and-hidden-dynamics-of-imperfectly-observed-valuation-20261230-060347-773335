"""Block bootstrap, long run covariance and forecast comparison statistics."""

import numpy as np
from scipy import stats
from statsmodels.stats.sandwich_covariance import S_hac_simple

from src import config
from src.inference import block_indices


def bootstrap_indices(n: int, reps: int, rng: np.random.Generator,
                      block_length: float = config.BLOCK_LENGTH) -> np.ndarray:
    """(reps, n) time indices of stationary bootstrap draws, shared by all series."""
    return np.stack([block_indices(n, block_length, rng) for _ in range(reps)])


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Equal tailed percentile interval of bootstrap draws."""
    low, high = np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def newey_west_lags(n: int, rule: float = config.NEWEY_WEST_RULE) -> int:
    """Bandwidth floor(c (n / 100)^(2/9))."""
    return int(np.floor(rule * (n / 100.0) ** (2.0 / 9.0)))


def long_run_covariance(moments: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Bartlett (Newey-West) long run covariance of (n, k) moments about their mean
    (statsmodels S_hac_simple)."""
    z = np.asarray(moments, dtype=float)
    z = z - z.mean(axis=0)
    n = z.shape[0]
    lags = newey_west_lags(n) if lags is None else lags
    return np.atleast_2d(S_hac_simple(z, nlags=lags)) / n


def clark_west(target: np.ndarray, small: np.ndarray, large: np.ndarray,
               horizon: int = 1) -> tuple[float, float]:
    """Clark-West (2007) statistic and one sided p-value for a larger model against
    a nested smaller one: f = e_s^2 - (e_l^2 - (f_s - f_l)^2), tested for a positive
    mean with a Newey-West variance (lags from the horizon)."""
    target, small, large = (np.asarray(v, dtype=float) for v in (target, small, large))
    adjusted = ((target - small) ** 2 - (target - large) ** 2 + (small - large) ** 2)
    n = adjusted.size
    variance = long_run_covariance(adjusted[:, None], max(newey_west_lags(n), horizon - 1))
    statistic = adjusted.mean() / np.sqrt(variance[0, 0] / n)
    return float(statistic), float(stats.norm.sf(statistic))


def autocorrelation(y: np.ndarray, lag: int) -> float:
    """Sample autocorrelation at ``lag`` about the sample mean."""
    z = np.asarray(y, dtype=float) - np.mean(y)
    return float(np.dot(z[lag:], z[: z.size - lag]) / np.dot(z, z))


def autocorrelations(y: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Sample autocorrelations of one series at several lags."""
    return np.array([autocorrelation(y, lag) for lag in lags])
