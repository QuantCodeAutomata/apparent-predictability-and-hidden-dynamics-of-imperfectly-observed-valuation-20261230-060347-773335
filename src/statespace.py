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
_GRID_PHI, _GRID_A = (g.ravel() for g in np.meshgrid(config.PHI_GRID, config.A_GRID,
                                                     indexing="ij"))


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
    observed = 0
    for t in range(n):
        if np.isnan(y[t]):  # missing observation: prediction without update
            x = phi * x
            p = phi * phi * p + q
            steady = False
            continue
        observed += 1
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
    n = observed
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
def _fit_ar1_missing(y: np.ndarray, phi_max: float, coarse_step: float, levels: int) -> tuple:
    """AR(1) grid search by the Kalman recursion (a = 1), for series with gaps."""
    best_ll, best_phi, best_s2 = -np.inf, 0.0, 0.0
    low, high, step = -phi_max, phi_max, coarse_step
    for _ in range(levels + 1):
        count = int(np.ceil((high - low) / step - 1e-9)) + 1
        for i in range(count):
            phi = min(low + i * step, high)
            ll, s2 = _concentrated_loglik(y, phi, 1.0)
            if ll > best_ll:
                best_ll, best_phi, best_s2 = ll, phi, s2
        low = max(best_phi - step, -phi_max)
        high = min(best_phi + step, phi_max)
        step /= 10.0
    return best_phi, best_s2, best_ll


_BLOCK = 16  # time steps between logarithm updates and steady state checks


@njit(cache=True)
def _batch_loglik(y: np.ndarray, phi: np.ndarray, a: np.ndarray) -> tuple:
    """Concentrated log likelihoods and scales at many (phi, a) points at once.

    Same Kalman recursion as ``_concentrated_loglik``; the loop over points is inside
    the loop over time, and the gains are frozen once every variance has converged.
    """
    n = y.shape[0]
    size = phi.shape[0]
    if np.isnan(y).any():
        loglik = np.empty(size)
        sigma2 = np.empty(size)
        for k in range(size):
            loglik[k], sigma2[k] = _concentrated_loglik(y, phi[k], a[k])
        return loglik, sigma2
    phi2 = phi * phi
    q = a * (1.0 - phi2)
    r = 1.0 - a
    p = a.copy()
    x = np.zeros(size)
    product = np.ones(size)
    sum_log_f = np.zeros(size)
    sum_v2_f = np.zeros(size)
    t = 0
    steady = False
    while t < n and not steady:
        end = min(t + _BLOCK, n)
        for s in range(t, end):
            value = y[s]
            for k in range(size):
                f = p[k] + r[k]
                gain = p[k] / f
                v = value - x[k]
                product[k] *= f
                sum_v2_f[k] += v * v / f
                x[k] = phi[k] * (x[k] + gain * v)
                p[k] = phi2[k] * p[k] * (1.0 - gain) + q[k]
        t = end
        steady = True
        for k in range(size):
            sum_log_f[k] += np.log(product[k])
            product[k] = 1.0
            if abs(phi2[k] * p[k] * (1.0 - p[k] / (p[k] + r[k])) + q[k] - p[k]) >= _STEADY_TOL:
                steady = False
    if t < n:
        f = p + r
        inverse = 1.0 / f
        carry = phi * (1.0 - p * inverse)
        load = phi * p * inverse
        for s in range(t, n):
            value = y[s]
            for k in range(size):
                v = value - x[k]
                sum_v2_f[k] += v * v * inverse[k]
                x[k] = carry[k] * x[k] + load[k] * value
        sum_log_f += (n - t) * np.log(f)
    sigma2 = sum_v2_f / n
    loglik = -0.5 * (n * (_LOG_2PI + 1.0) + n * np.log(sigma2) + sum_log_f)
    return loglik, sigma2


@njit(cache=True)
def _refine(y: np.ndarray, phi0: float, a0: float, ll0: float, s20: float, dphi: float,
            da: float, levels: int, phi_max: float, a_min: float,
            stop_loglik: float) -> tuple:
    """3x3 grids around the current best point, re-centred while the likelihood
    improves and halved when it does not."""
    best_phi, best_a, best_ll, best_s2 = phi0, a0, ll0, s20
    phis = np.empty(8)
    shares = np.empty(8)
    halvings = 0
    while halvings <= levels and best_ll < stop_loglik:
        centre_phi, centre_a, centre_ll = best_phi, best_a, best_ll
        k = 0
        for i in range(-1, 2):
            for j in range(-1, 2):
                if i == 0 and j == 0:
                    continue
                phis[k] = min(max(centre_phi + i * dphi, -phi_max), phi_max)
                shares[k] = min(max(centre_a + j * da, a_min), 1.0)
                k += 1
        ll, s2 = _batch_loglik(y, phis, shares)
        best = np.argmax(ll)
        if ll[best] > best_ll:
            best_ll, best_s2 = ll[best], s2[best]
            best_phi, best_a = phis[best], shares[best]
        if best_ll - centre_ll < 1e-7:
            dphi *= 0.5
            da *= 0.5
            halvings += 1
    return best_phi, best_a, best_s2, best_ll


@njit(cache=True)
def _grid_search(y: np.ndarray, phis: np.ndarray, shares: np.ndarray, n_starts: int,
                 levels: int, phi_max: float, a_min: float, dphi: float, da: float,
                 stop_loglik: float) -> tuple:
    """Coarse grid, then refinement of the best n_starts mutually distant points.

    The search returns as soon as the log likelihood reaches ``stop_loglik``.
    """
    surface, scales = _batch_loglik(y, phis, shares)
    order = np.argsort(-surface, kind="mergesort")
    top = order[0]
    best = (phis[top], shares[top], scales[top], surface[top])
    chosen = np.empty(n_starts, dtype=np.int64)
    found = 0
    for k in order:
        if best[3] >= stop_loglik:
            break
        distinct = True
        for m in range(found):
            if (abs(phis[k] - phis[chosen[m]]) <= 2 * dphi
                    and abs(shares[k] - shares[chosen[m]]) <= 2 * da):
                distinct = False
        if not distinct:
            continue
        chosen[found] = k
        found += 1
        candidate = _refine(y, phis[k], shares[k], surface[k], scales[k], dphi, da,
                            levels, phi_max, a_min, stop_loglik)
        if candidate[3] > best[3]:
            best = candidate
        if found == n_starts:
            break
    return best


def fit_ar1(y: np.ndarray) -> Fit:
    """Exact Gaussian ML of a zero-mean AR(1), phi in [-PHI_MAX, PHI_MAX]; NaN marks
    missing observations."""
    y = np.ascontiguousarray(y, dtype=float)
    assert y.ndim == 1 and np.isfinite(y).sum() >= 3 and not np.isinf(y).any(), "invalid series"
    search = _fit_ar1_missing if np.isnan(y).any() else _fit_ar1
    phi, s2, ll = search(y, config.PHI_MAX, config.AR1_COARSE_STEP, config.AR1_LEVELS)
    return Fit(phi, 1.0, s2, ll)


def fit_state_space(y: np.ndarray, ar1: Fit | None = None,
                    stop_loglik: float = np.inf) -> Fit:
    """ML estimate of the state space model for a zero-mean series; includes a = 1.

    With ``stop_loglik`` the search stops at the first point reaching it (used by the
    bootstrap, which only needs to know whether the likelihood ratio is exceeded).
    """
    y = np.ascontiguousarray(y, dtype=float)
    assert y.ndim == 1 and np.isfinite(y).sum() >= 3 and not np.isinf(y).any(), "invalid series"
    phi, a, s2, ll = _grid_search(
        y, _GRID_PHI, _GRID_A, config.GRID_STARTS, config.GRID_LEVELS,
        config.PHI_MAX, config.A_MIN, config.PHI_REFINE_STEP, config.A_REFINE_STEP,
        stop_loglik,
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
        if np.isnan(y[t]):
            persistent[t] = x
            x = phi * x
            p = phi * phi * p + q
            continue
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
