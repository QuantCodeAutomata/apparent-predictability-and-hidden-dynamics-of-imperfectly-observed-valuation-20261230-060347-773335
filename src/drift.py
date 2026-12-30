"""Drifting and shifting mean descriptions of a gap (paper Sections 4.4 and S7).

M0: y_t = m + x_t + n_t (constant mean), M1: y_t = m_t + x_t + n_t with
m_{t+1} = m_t + xi_{t+1}, M2: a single break in the mean.  x is an AR(1) and n is
white noise.  M0 and M1 share one exact diffuse Kalman filter for the mean, so their
likelihoods are comparable.  Parameters are (phi, a, lam): signal share a = Var(x) /
(Var(x) + Var(n)) and lam = Var(xi) / (Var(x) + Var(n)); that total variance is
concentrated out of the likelihood.
Custom implementation of the paper's estimator (no library equivalent with the
share parameterization and the boundary solution lam = 0).
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from src import config, statespace as ss

_LOG_LAM_BOUNDS = (np.log(1e-8), np.log(100.0))
_PHI_BOUNDS = (-config.PHI_MAX, config.PHI_MAX)
_A_BOUNDS = (config.A_MIN, 1.0)


class MeanFit(NamedTuple):
    """Maximum likelihood estimate of a mean-model."""

    phi: float
    a: float
    lam: float
    sigma2: float
    loglik: float


@njit(cache=True)
def _filter(y: np.ndarray, phi: float, a: float, lam: float) -> tuple:
    """Exact diffuse Kalman filter of (m, x); returns (loglik, scale, m_t|t, x_t|t).

    The first observation initializes the diffuse mean and adds nothing to the
    likelihood (Durbin and Koopman exact initialization with one diffuse state).
    """
    n = y.shape[0]
    q = a * (1.0 - phi * phi)
    r = 1.0 - a
    mean = np.empty(n)
    persistent = np.empty(n)
    m, x = y[0], 0.0
    pmm, pmx, pxx = 1.0, -a, a
    mean[0], persistent[0] = m, x
    sum_log_f = 0.0
    sum_v2_f = 0.0
    for t in range(1, n):
        x = phi * x
        pmm += lam
        pmx = phi * pmx
        pxx = phi * phi * pxx + q
        v = y[t] - m - x
        f = pmm + 2.0 * pmx + pxx + r
        km = (pmm + pmx) / f
        kx = (pmx + pxx) / f
        m += km * v
        x += kx * v
        pmm -= km * km * f
        pxx -= kx * kx * f
        pmx -= km * kx * f
        sum_log_f += np.log(f)
        sum_v2_f += v * v / f
        mean[t], persistent[t] = m, x
    sigma2 = sum_v2_f / (n - 1)
    loglik = -0.5 * ((n - 1) * (np.log(2.0 * np.pi) + 1.0 + np.log(sigma2)) + sum_log_f)
    return loglik, sigma2, mean, persistent


def diffuse_loglik(y: np.ndarray, phi: float, a: float, lam: float = 0.0) -> float:
    """Concentrated exact diffuse log likelihood at (phi, a, lam)."""
    return _filter(np.ascontiguousarray(y, dtype=float), phi, a, lam)[0]


def _fit_at(y: np.ndarray, phi: float, a: float, lam: float) -> MeanFit:
    loglik, sigma2, _, _ = _filter(y, phi, a, lam)
    return MeanFit(float(phi), float(a), float(lam), float(sigma2), float(loglik))


def fit_constant_mean(y: np.ndarray) -> MeanFit:
    """M0 by exact maximum likelihood: coarse grid, then L-BFGS-B from the best points."""
    y = np.ascontiguousarray(y, dtype=float)
    grid = [(phi, a) for phi in np.linspace(-0.95, 0.99, 30) for a in np.linspace(0.02, 1.0, 15)]
    grid.sort(key=lambda p: -_filter(y, p[0], p[1], 0.0)[0])
    best = None
    for start in grid[:4]:
        out = minimize(lambda p: -_filter(y, p[0], p[1], 0.0)[0], start, method="L-BFGS-B",
                       bounds=(_PHI_BOUNDS, _A_BOUNDS))
        if best is None or out.fun < best.fun:
            best = out
    return _fit_at(y, best.x[0], best.x[1], 0.0)


def fit_drifting_mean(y: np.ndarray, positive_phi: bool = False,
                      constant: MeanFit | None = None) -> MeanFit:
    """M1 from several starting values; ``positive_phi`` restricts phi to [0, PHI_MAX].

    The boundary lam = 0 (the constant mean model) is part of the parameter space.
    """
    y = np.ascontiguousarray(y, dtype=float)
    phi_bounds = (0.0, config.PHI_MAX) if positive_phi else _PHI_BOUNDS
    constant = constant or fit_constant_mean(y)
    starts = [(phi, a, np.log(lam))
              for phi in config.DRIFT_PHI_STARTS if phi >= phi_bounds[0]
              for a in (0.1, 0.5, 0.9) for lam in (1e-3, 3e-2, 0.5)]
    starts.sort(key=lambda p: -_filter(y, p[0], p[1], np.exp(p[2]))[0])
    best = None
    for start in starts[:8]:
        out = minimize(lambda p: -_filter(y, p[0], p[1], np.exp(p[2]))[0], start,
                       method="L-BFGS-B", bounds=(phi_bounds, _A_BOUNDS, _LOG_LAM_BOUNDS))
        if best is None or out.fun < best.fun:
            best = out
    fit = _fit_at(y, best.x[0], best.x[1], np.exp(best.x[2]))
    if constant.phi >= phi_bounds[0] and constant.loglik >= fit.loglik - 1e-6:
        return constant
    return fit


def fit_break_mean(y: np.ndarray) -> dict:
    """M2: break date maximizing the concentrated likelihood of the main text on the
    series demeaned within the two segments."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    first, last = (int(np.ceil(config.BREAK_RANGE[0] * n)),
                   int(np.floor(config.BREAK_RANGE[1] * n)))
    best = None
    for date in range(first, last + 1):
        z = np.concatenate([y[:date] - y[:date].mean(), y[date:] - y[date:].mean()])
        fit = ss.fit_state_space(z)
        if best is None or fit.loglik > best["fit"].loglik:
            best = {"date": date, "fit": fit}
    return best


def half_life(phi: float) -> float:
    """Days until half of a latent displacement has been corrected (0 < phi < 1)."""
    return float(np.log(0.5) / np.log(phi)) if 0.0 < phi < 1.0 else np.nan


def transient_share(phi: float, a: float, lam: float = 0.0) -> float:
    """2 Var(n) over the model implied mean squared daily change of y."""
    noise = 2.0 * (1.0 - a)
    return noise / (noise + 2.0 * a * (1.0 - phi) + lam)


def lr_pvalue(lr: float) -> float:
    """p-value under the equal mixture of chi squared(0) and chi squared(1)."""
    return 1.0 if lr <= 1e-8 else float(0.5 * chi2.sf(lr, 1))


def bic(loglik: float, parameters: int, n: int) -> float:
    """Bayesian information criterion."""
    return -2.0 * loglik + parameters * np.log(n)


def preferred_model(bic_values: dict, break_extra: int, n: int) -> str:
    """Model of smallest BIC when M2 is charged ``break_extra`` parameters beyond M0."""
    adjusted = dict(bic_values)
    adjusted["M2"] += (break_extra - config.BREAK_BIC_EXTRA) * np.log(n)
    return min(adjusted, key=adjusted.get)


def compare_models(y: np.ndarray) -> dict:
    """All three descriptions of one series (basis points).

    BIC counts: M0 (phi, a, scale, mean) = 4, M1 adds the drift variance, M2 adds a
    second mean and the break date.  M2 is compared with M0 through the concentrated
    likelihoods of the main text, which share one treatment of the mean.
    """
    y = np.ascontiguousarray(y, dtype=float)
    n = len(y)
    m0 = fit_constant_mean(y)
    free = fit_drifting_mean(y, constant=m0)
    m1 = free if free.phi > 0 else fit_drifting_mean(y, positive_phi=True, constant=m0)
    concentrated = ss.fit_state_space(y - y.mean())
    m2 = fit_break_mean(y)
    lr = max(2.0 * (free.loglik - m0.loglik), 0.0)
    bic0 = bic(m0.loglik, 4, n)
    bic_values = {
        "M0": bic0,
        "M1": bic(free.loglik, 5, n),
        "M2": bic0 + bic(m2["fit"].loglik, 4 + config.BREAK_BIC_EXTRA, n)
        - bic(concentrated.loglik, 4, n),
    }
    out = {
        "lr": lr, "p_value": lr_pvalue(lr),
        "zero_drift": bool(free.loglik - m0.loglik <= 1e-6),
        "negative_phi": bool(free.phi < 0),
        "preferred": preferred_model(bic_values, config.BREAK_BIC_EXTRA, n),
        **{f"preferred_extra{k}": preferred_model(bic_values, k, n)
           for k in config.BREAK_BIC_EXTRA_SENSITIVITY},
        "phi_M0": m0.phi, "a_M0": m0.a, "phi_M1": m1.phi, "a_M1": m1.a, "lam_M1": m1.lam,
        "phi_M2": m2["fit"].phi, "a_M2": m2["fit"].a, "break_index": m2["date"],
    }
    for name, fit, lam in (("M0", m0, 0.0), ("M1", m1, m1.lam), ("M2", m2["fit"], 0.0)):
        out[f"speed_{name}"] = 1.0 - fit.phi
        out[f"half_life_{name}"] = half_life(fit.phi)
        out[f"transient_{name}"] = transient_share(fit.phi, fit.a, lam)
    return out


def likelihood_profile(y: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    """Profile log likelihood over the latent speed 1 - phi, relative to the fund's
    maximum: array (2, len(speeds)) for M0 and M1."""
    y = np.ascontiguousarray(y, dtype=float)
    profile = np.empty((2, len(speeds)))
    previous = (0.3, np.log(1e-2))
    for k, speed in enumerate(speeds):
        phi = 1.0 - speed
        out = minimize_scalar(lambda a: -_filter(y, phi, a, 0.0)[0], bounds=_A_BOUNDS,
                              method="bounded")
        profile[0, k] = -out.fun
        best = None
        for start in (previous, (0.1, np.log(3e-2)), (0.8, np.log(1e-3))):
            run = minimize(lambda p: -_filter(y, phi, p[0], np.exp(p[1]))[0], start,
                           method="L-BFGS-B", bounds=(_A_BOUNDS, _LOG_LAM_BOUNDS))
            if best is None or run.fun < best.fun:
                best = run
        previous = tuple(best.x)
        profile[1, k] = max(-best.fun, profile[0, k])
    return profile - profile.max(axis=1, keepdims=True)


def frozen_forecast_r2(y: np.ndarray, split: int, horizons: tuple) -> dict:
    """Out of sample R^2 (against no change) of M0 and M1 frozen on the estimation
    block; {"M0": (horizons,), "M1": (horizons,)}."""
    y = np.ascontiguousarray(y, dtype=float)
    m0 = fit_constant_mean(y[:split])
    m1 = fit_drifting_mean(y[:split], constant=m0)
    if m1.phi < 0:
        m1 = fit_drifting_mean(y[:split], positive_phi=True, constant=m0)
    # M0 keeps the constant mean at its estimation block value; M1 filters the mean.
    level = _filter(y[:split], m0.phi, m0.a, 0.0)[2][-1]
    state_space = ss.Fit(m0.phi, m0.a, m0.sigma2, 0.0)
    _, _, drifting, latent = _filter(y, m1.phi, m1.a, m1.lam)
    paths = {
        "M0": (np.full(len(y), level), ss.kalman_filter(y - level, state_space).persistent,
               m0.phi),
        "M1": (drifting, latent, m1.phi),
    }
    out = {}
    for name, (mean, persistent, phi) in paths.items():
        values = []
        for h in horizons:
            origins = np.arange(split, len(y) - h)
            error = y[origins + h] - mean[origins] - phi ** h * persistent[origins]
            change = y[origins + h] - y[origins]
            values.append(1.0 - np.sum(error ** 2) / np.sum(change ** 2))
        out[name] = np.array(values)
    return out
