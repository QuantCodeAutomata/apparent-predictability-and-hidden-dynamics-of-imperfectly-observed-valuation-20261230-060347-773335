"""Persistent-plus-white-noise state space model of Proposition 3(c).

y_t = x_t + n_t, x_{t+1} = phi x_t + eta_{t+1}, with signal share a = Var(x) / Var(y).
The mean is fixed at the sample mean, the total variance is concentrated out of the
Gaussian likelihood and (phi, a) are found by nested grid search (paper Section 4.2).
a = 1 is the first order autoregression, evaluated by the same Kalman recursion.
Custom implementation: the grid-search estimator with a concentrated scale is not
available in statsmodels, and the bootstrap tests need hundreds of thousands of fits.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

from src import config

_LOG_2PI = np.log(2.0 * np.pi)
_STEADY_TOL = 1e-12


class Fit(NamedTuple):
    """Maximum likelihood estimate of (phi, a, sigma2) and its log likelihood."""

    phi: float
    a: float
    sigma2: float
    loglik: float


@njit(cache=True)
def _concentrated_loglik(y: np.ndarray, phi: float, a: float) -> tuple[float, float]:
    """Exact Gaussian log likelihood with the scale concentrated out, and the scale."""
    n = y.shape[0]
    q = a * (1.0 - phi * phi)
    r = 1.0 - a
    p = a
    x = 0.0
    sum_log_f = 0.0
    sum_v2_f = 0.0
    f = 1.0
    gain = 0.0
    log_f = 0.0
    steady = False
    for t in range(n):
        if not steady:
            f = p + r
            gain = p / f
            log_f = np.log(f)
            p_next = phi * phi * p * (1.0 - gain) + q
            steady = abs(p_next - p) < _STEADY_TOL
            p = p_next
        v = y[t] - x
        sum_log_f += log_f
        sum_v2_f += v * v / f
        x = phi * (x + gain * v)
    sigma2 = sum_v2_f / n
    loglik = -0.5 * (n * (_LOG_2PI + 1.0) + n * np.log(sigma2) + sum_log_f)
    return loglik, sigma2


@njit(cache=True)
def _ar1_loglik_from_stats(n: int, first_sq: float, s00: float, s01: float, s11: float,
                           phi: float) -> tuple[float, float]:
    """Exact AR(1) likelihood (a = 1) from sufficient statistics."""
    one_minus = 1.0 - phi * phi
    ssr = s11 - 2.0 * phi * s01 + phi * phi * s00
    sigma2 = (first_sq + ssr / one_minus) / n
    loglik = -0.5 * (n * (_LOG_2PI + 1.0) + n * np.log(sigma2) + (n - 1) * np.log(one_minus))
    return loglik, sigma2


@njit(cache=True)
def _fit_ar1(y: np.ndarray, phi_max: float, coarse_step: float, levels: int) -> tuple:
    n = y.shape[0]
    s00 = 0.0
    s01 = 0.0
    s11 = 0.0
    for t in range(1, n):
        s00 += y[t - 1] * y[t - 1]
        s01 += y[t - 1] * y[t]
        s11 += y[t] * y[t]
    first_sq = y[0] * y[0]
    best_ll = -np.inf
    best_phi = 0.0
    best_s2 = 0.0
    low = -phi_max
    high = phi_max
    step = coarse_step
    for _ in range(levels + 1):
        count = int(np.ceil((high - low) / step - 1e-9)) + 1
        for i in range(count):
            phi = min(low + i * step, high)
            ll, s2 = _ar1_loglik_from_stats(n, first_sq, s00, s01, s11, phi)
            if ll > best_ll:
                best_ll, best_phi, best_s2 = ll, phi, s2
        low = max(best_phi - step, -phi_max)
        high = min(best_phi + step, phi_max)
        step /= 10.0
    return best_phi, best_s2, best_ll


@njit(cache=True)
def _refine(y: np.ndarray, phi0: float, a0: float, dphi: float, da: float, levels: int,
            phi_max: float, a_min: float) -> tuple:
    """5x5 grids around the current best point, re-centred while the likelihood
    improves and halved when it does not."""
    best_phi, best_a = phi0, a0
    best_ll, best_s2 = _concentrated_loglik(y, phi0, a0)
    halvings = 0
    while halvings < levels:
        centre_phi, centre_a, centre_ll = best_phi, best_a, best_ll
        for i in range(-2, 3):
            phi = min(max(centre_phi + i * dphi, -phi_max), phi_max)
            for j in range(-2, 3):
                if i == 0 and j == 0:
                    continue
                a = min(max(centre_a + j * da, a_min), 1.0)
                ll, s2 = _concentrated_loglik(y, phi, a)
                if ll > best_ll:
                    best_ll, best_s2, best_phi, best_a = ll, s2, phi, a
        if best_ll - centre_ll < 1e-7:
            dphi *= 0.5
            da *= 0.5
            halvings += 1
    return best_phi, best_a, best_s2, best_ll


@njit(cache=True)
def _grid_search(y: np.ndarray, phi_grid: np.ndarray, a_grid: np.ndarray, n_starts: int,
                 levels: int, phi_max: float, a_min: float, dphi: float, da: float) -> tuple:
    """Coarse grid, then refinement of the best n_starts mutually distant points."""
    n_phi = phi_grid.shape[0]
    n_a = a_grid.shape[0]
    surface = np.empty((n_phi, n_a))
    for i in range(n_phi):
        for j in range(n_a):
            surface[i, j] = _concentrated_loglik(y, phi_grid[i], a_grid[j])[0]
    order = np.argsort(-surface.ravel(), kind="mergesort")
    chosen_phi = np.full(n_starts, np.inf)
    chosen_a = np.full(n_starts, np.inf)
    best = (0.0, 1.0, 1.0, -np.inf)
    found = 0
    for k in order:
        phi = phi_grid[k // n_a]
        a = a_grid[k % n_a]
        distinct = True
        for m in range(found):
            if abs(phi - chosen_phi[m]) <= 2 * dphi and abs(a - chosen_a[m]) <= 2 * da:
                distinct = False
        if not distinct:
            continue
        chosen_phi[found] = phi
        chosen_a[found] = a
        found += 1
        candidate = _refine(y, phi, a, dphi, da, levels, phi_max, a_min)
        if candidate[3] > best[3]:
            best = candidate
        if found == n_starts:
            break
    return best


def fit_ar1(y: np.ndarray) -> Fit:
    """Exact Gaussian ML of a zero-mean AR(1), phi in [-PHI_MAX, PHI_MAX]."""
    y = np.ascontiguousarray(y, dtype=float)
    assert y.ndim == 1 and y.size >= 3 and np.isfinite(y).all(), "invalid series"
    phi, s2, ll = _fit_ar1(y, config.PHI_MAX, config.AR1_COARSE_STEP, config.AR1_LEVELS)
    return Fit(phi, 1.0, s2, ll)


def fit_state_space(y: np.ndarray, ar1: Fit | None = None) -> Fit:
    """ML estimate of the state space model for a zero-mean series; includes a = 1."""
    y = np.ascontiguousarray(y, dtype=float)
    assert y.ndim == 1 and y.size >= 3 and np.isfinite(y).all(), "invalid series"
    phi, a, s2, ll = _grid_search(
        y, config.PHI_GRID, config.A_GRID, config.GRID_STARTS, config.GRID_LEVELS,
        config.PHI_MAX, config.A_MIN, config.PHI_REFINE_STEP, config.A_REFINE_STEP,
    )
    ar1 = ar1 or fit_ar1(y)
    if ar1.loglik >= ll:
        return ar1
    return Fit(phi, a, s2, ll)


def loglik(y: np.ndarray, phi: float, a: float) -> float:
    """Concentrated log likelihood of a zero-mean series at (phi, a)."""
    return _concentrated_loglik(np.ascontiguousarray(y, dtype=float), phi, a)[0]


def is_admissible(phi: float) -> bool:
    """The latent reading of the persistent component needs 0 < phi < 1."""
    return 0.0 < phi < 1.0


def transient_share(phi: float, a: float) -> float:
    """Share (1 - a) / kappa_y of the mean squared daily change (Proposition 3(b)),
    with the model-implied apparent speed kappa_y = 1 - a phi (Proposition 3(c)).
    Zero where the latent reading is not admissible."""
    if not is_admissible(phi):
        return 0.0
    return (1.0 - a) / (1.0 - a * phi)


class Filtered(NamedTuple):
    """Kalman filter output, in the units of y (zero-mean)."""

    persistent: np.ndarray  # E[x_t | y_1..y_t]
    predicted: np.ndarray  # E[y_t | y_1..y_{t-1}]
    innovation: np.ndarray  # y_t - predicted
    variance: np.ndarray  # innovation variance F_t * sigma2


@njit(cache=True)
def _filter(y: np.ndarray, phi: float, a: float) -> tuple:
    n = y.shape[0]
    q = a * (1.0 - phi * phi)
    r = 1.0 - a
    p = a
    x = 0.0
    persistent = np.empty(n)
    predicted = np.empty(n)
    f_all = np.empty(n)
    for t in range(n):
        f = p + r
        gain = p / f
        predicted[t] = x
        f_all[t] = f
        x_filtered = x + gain * (y[t] - x)
        persistent[t] = x_filtered
        x = phi * x_filtered
        p = phi * phi * p * (1.0 - gain) + q
    return persistent, predicted, f_all


def kalman_filter(y: np.ndarray, fit: Fit) -> Filtered:
    """Filtered persistent component and one-step prediction errors of a fitted model."""
    y = np.ascontiguousarray(y, dtype=float)
    persistent, predicted, f = _filter(y, fit.phi, fit.a)
    return Filtered(persistent, predicted, y - predicted, f * fit.sigma2)


def standardized_errors(y: np.ndarray, fit: Fit) -> np.ndarray:
    """One-step prediction errors divided by their standard deviation."""
    out = kalman_filter(y, fit)
    return out.innovation / np.sqrt(out.variance)


@njit(cache=True)
def _rebuild(errors: np.ndarray, phi: float, a: float, sigma2: float) -> np.ndarray:
    n = errors.shape[0]
    q = a * (1.0 - phi * phi)
    r = 1.0 - a
    p = a
    x = 0.0
    y = np.empty(n)
    for t in range(n):
        f = p + r
        gain = p / f
        v = np.sqrt(f * sigma2) * errors[t]
        y[t] = x + v
        x = phi * (x + gain * v)
        p = phi * phi * p * (1.0 - gain) + q
    return y


def rebuild_from_errors(errors: np.ndarray, fit: Fit) -> np.ndarray:
    """Series with the given standardized one-step errors under the fitted model
    (innovations representation; used by the model based bootstrap)."""
    return _rebuild(np.ascontiguousarray(errors, dtype=float), fit.phi, fit.a, fit.sigma2)


def forecast(filtered_persistent: np.ndarray, fit: Fit, horizon: int) -> np.ndarray:
    """h-step forecast phi^h E[x_t | y_1..y_t] of the zero-mean series."""
    return fit.phi ** horizon * filtered_persistent
