"""Test of no transient component (a = 1), model based bootstrap and intervals.

The likelihood ratio of the state space model against the first order
autoregression is on the boundary of the parameter space, so its null
distribution is simulated from the fitted autoregression (paper Section 4.2).
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from src import config
from src import statespace as ss


class TestResult(NamedTuple):
    """Likelihood ratio test of a = 1 for one series."""

    lr: float
    pvalue: float
    state_space: ss.Fit
    ar1: ss.Fit


def demean(y: np.ndarray) -> np.ndarray:
    """Series minus its sample mean (the mean is set at the sample mean); NaN marks
    missing observations."""
    y = np.asarray(y, dtype=float)
    return y - np.nanmean(y)


def autocorrelation_observed(y: np.ndarray, lag: int) -> float:
    """Sample autocorrelation about the mean over the pairs that are observed."""
    z = demean(y)
    return float(np.nansum(z[lag:] * z[:-lag]) / np.nansum(z * z))


def estimate(y: np.ndarray) -> tuple[ss.Fit, ss.Fit]:
    """(state space fit, AR(1) fit) of a series demeaned at its sample mean."""
    z = demean(y)
    ar1 = ss.fit_ar1(z)
    return ss.fit_state_space(z, ar1), ar1


@njit(cache=True)
def _recursion(first: float, shocks: np.ndarray, phi: float) -> np.ndarray:
    n = shocks.shape[0] + 1
    y = np.empty(n)
    y[0] = first
    for t in range(1, n):
        y[t] = phi * y[t - 1] + shocks[t - 1]
    return y


def block_indices(n: int, block_length: float, rng: np.random.Generator) -> np.ndarray:
    """Time indices of one stationary bootstrap draw (Politis-Romano, circular)."""
    new_block = rng.random(n) < 1.0 / block_length
    new_block[0] = True
    starts = rng.integers(0, n, size=n)
    block_id = np.cumsum(new_block) - 1
    block_first = np.flatnonzero(new_block)
    offset = np.arange(n) - block_first[block_id]
    return (starts[block_first][block_id] + offset) % n


def simulate_null(z: np.ndarray, phi: float, method: str,
                  rng: np.random.Generator) -> np.ndarray:
    """One series under the fitted autoregression.

    method: "resample" draws the residuals independently; "wild" keeps each
    residual at its date with an independent random sign (recursive design of
    Goncalves and Kilian); "block" uses a stationary block bootstrap.
    """
    missing = np.isnan(z)
    residuals = z[1:] - phi * z[:-1]
    residuals = np.where(np.isnan(residuals), 0.0, residuals - np.nanmean(residuals))
    n = residuals.size
    if method == "resample":
        shocks = residuals[rng.integers(0, n, size=n)]
    elif method == "wild":
        shocks = residuals * rng.choice(np.array([-1.0, 1.0]), size=n)
    elif method == "block":
        shocks = residuals[block_indices(n, config.BLOCK_LENGTH, rng)]
    else:
        raise ValueError(f"unknown bootstrap method: {method}")
    first = z[0] if method == "wild" else z[~missing][rng.integers(0, z.size - missing.sum())]
    path = _recursion(first, shocks, phi)
    path[missing] = np.nan
    return path


def lr_statistic(y: np.ndarray) -> tuple[float, ss.Fit, ss.Fit]:
    """(LR of the state space model against the AR(1), state space fit, AR(1) fit)."""
    state_space, ar1 = estimate(y)
    lr = 2.0 * (state_space.loglik - ar1.loglik)
    return (lr if lr > 1e-8 else 0.0), state_space, ar1


def null_distribution(y: np.ndarray, reps: int, rng: np.random.Generator,
                      method: str = "resample") -> np.ndarray:
    """LR statistics of ``reps`` series simulated under the AR(1) fitted to ``y``."""
    z = demean(y)
    phi = ss.fit_ar1(z).phi
    return np.array([lr_statistic(simulate_null(z, phi, method, rng))[0]
                     for _ in range(reps)])


def bootstrap_pvalue(lr: float, null: np.ndarray) -> float:
    """p = (1 + #{LR* >= LR}) / (reps + 1); one when the statistic is zero."""
    if lr <= 0.0:
        return 1.0
    return (1.0 + np.count_nonzero(null >= lr)) / (null.size + 1.0)


def lr_test(y: np.ndarray, reps: int, rng: np.random.Generator,
            method: str = "resample", sequential: bool = False) -> TestResult:
    """Parametric bootstrap likelihood ratio test of a = 1.

    Both models are re-estimated in each of ``reps`` replications. With
    ``sequential`` the replications stop once the p-value is certain to exceed
    TEST_LEVEL; rejections at that level or below are unchanged, and p-values above
    it are lower bounds.
    """
    z = demean(y)
    lr, state_space, ar1 = lr_statistic(y)
    if lr <= 0.0:
        return TestResult(0.0, 1.0, state_space, ar1)
    max_exceed = config.TEST_LEVEL * (reps + 1) - 1.0 if sequential else reps
    exceed = 0
    for _ in range(reps):
        draw = demean(simulate_null(z, ar1.phi, method, rng))
        null_ar = ss.fit_ar1(draw)
        threshold = null_ar.loglik + 0.5 * lr
        exceed += ss.fit_state_space(draw, null_ar, threshold).loglik >= threshold
        if exceed > max_exceed:
            break
    return TestResult(lr, (1.0 + exceed) / (reps + 1.0), state_space, ar1)


def rejects(pvalue: float) -> bool:
    """Decision at the nominal level of Section 4.2."""
    return pvalue <= config.TEST_LEVEL


def benjamini_yekutieli(pvalues: np.ndarray) -> np.ndarray:
    """Boolean rejections of the Benjamini-Yekutieli procedure (statsmodels fdr_by)."""
    return multipletests(np.asarray(pvalues), alpha=config.FDR_LEVEL, method="fdr_by")[0]


def model_bootstrap_series(y: np.ndarray, fit: ss.Fit, errors: np.ndarray) -> np.ndarray:
    """Series rebuilt from resampled standardized errors, at the mean of ``y``."""
    return np.mean(y) + ss.rebuild_from_errors(errors, fit)


def latent_speed_interval(y: np.ndarray, fit: ss.Fit, reps: int,
                          rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile interval of 1 - phi from a model based bootstrap that
    resamples the standardized prediction errors of the fitted model."""
    errors = ss.standardized_errors(demean(y), fit)
    errors = errors - errors.mean()
    speeds = np.empty(reps)
    for b in range(reps):
        draw = errors[rng.integers(0, errors.size, size=errors.size)]
        speeds[b] = 1.0 - ss.fit_state_space(demean(model_bootstrap_series(y, fit, draw))).phi
    low, high = np.quantile(speeds, [0.025, 0.975])
    return float(low), float(high)


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """95% Wilson interval of a proportion (statsmodels proportion_confint)."""
    low, high = proportion_confint(successes, trials, alpha=0.05, method="wilson")
    return float(low), float(high)
