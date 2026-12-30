"""Circulation of linear predictable energy in several gaps (Sections 3.2, 3.5, 4.4, S4, S9).

Series are (n, d) arrays. Gamma(h) = E[x_{t+h} x_t'], C = Gamma(1) - V,
Q = -(C + C'), A_h = (Gamma(h) - Gamma(h)') / 2, K = V^{-1/2} Q V^{-1/2} / 2 and
A_tilde = V^{-1/2} A V^{-1/2} (paper Corollary 1).
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy import stats

from src import config
from src.resampling import bootstrap_indices, long_run_covariance


class Decomposition(NamedTuple):
    """Terms of Eq. (6) and the circulation share of the linear predictable energy."""

    half_mean_speed: float  # kappa_bar / 2
    dispersion: float  # v_lambda / (2 kappa_bar)
    circulation: float  # E_A / (2 d kappa_bar)
    share: float  # E_A / [d (kappa_bar^2 + v_lambda) + E_A]
    antisymmetric_energy: float  # E_A


def center(x: np.ndarray) -> np.ndarray:
    """(n, d) series minus its column means."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("series must be a finite (n, d) array")
    return x - x.mean(axis=0)


def autocovariance(x: np.ndarray, lag: int) -> np.ndarray:
    """Sample Gamma(lag) = mean of x_{t+lag} x_t' for a centered series."""
    n = x.shape[0]
    return x[lag:].T @ x[:n - lag] / (n - lag)


def sqrt_and_inverse(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric square root of a positive definite matrix and its inverse."""
    values, vectors = np.linalg.eigh(v)
    if values.min() <= 0:
        raise np.linalg.LinAlgError("covariance is not positive definite")
    root = np.sqrt(values)
    return (vectors * root) @ vectors.T, (vectors / root) @ vectors.T


def decomposition(v: np.ndarray, gamma1: np.ndarray) -> Decomposition:
    """Eq. (6) terms from the covariance V and the lag one matrix Gamma(1)."""
    d = v.shape[0]
    _, inverse_root = sqrt_and_inverse(v)
    m = inverse_root @ (gamma1 - v) @ inverse_root.T  # whitened C
    k = -0.5 * (m + m.T)
    a = 0.5 * (m - m.T)
    speeds = np.linalg.eigvalsh(k)
    mean, variance = speeds.mean(), speeds.var()
    energy = float(np.sum(a * a))
    total = d * (mean**2 + variance) + energy
    return Decomposition(0.5 * mean, 0.5 * variance / mean, energy / (2 * d * mean),
                         energy / total, energy)


def sample_decomposition(x: np.ndarray) -> Decomposition:
    """Eq. (6) terms of a sample (n, d) series."""
    x = center(x)
    return decomposition(autocovariance(x, 0), autocovariance(x, 1))


def circulation_share(x: np.ndarray) -> float:
    """Observed circulation share of a sample."""
    return sample_decomposition(x).share


def population_observed(latent_share: float, speed: float, dimension: int,
                        signal_share: float) -> tuple[float, float]:
    """(linear predictable fraction, circulation share) of Y = X + eps with noise
    proportional to the latent covariance (Proposition 4(c)) for equal latent speeds."""
    energy_x = latent_share / (1.0 - latent_share) * dimension * speed**2
    mean = signal_share * speed + 1.0 - signal_share
    energy = signal_share**2 * energy_x
    total = dimension * mean**2 + energy
    return 0.5 * mean + energy / (2 * dimension * mean), energy / total


def antisymmetric_moments(x: np.ndarray, lag: int) -> np.ndarray:
    """(n - lag, d(d-1)/2) sample moments whose means are the elements of the whitened
    antisymmetric lag covariance above the diagonal (Section 4.4)."""
    x = center(x)
    _, inverse_root = sqrt_and_inverse(autocovariance(x, 0))
    w = x @ inverse_root.T
    lead, base = w[lag:], w[:-lag]
    rows, cols = np.triu_indices(x.shape[1], 1)
    return 0.5 * (lead[:, rows] * base[:, cols] - lead[:, cols] * base[:, rows])


def norm_test(x: np.ndarray, lag: int, reps: int, rng: np.random.Generator) -> float:
    """p-value of A_lag = 0: n ||mean moments||^2 against a stationary block bootstrap
    of the moments centred at their mean."""
    z = antisymmetric_moments(x, lag)
    n = z.shape[0]
    mean = z.mean(axis=0)
    statistic = n * float(mean @ mean)
    centred = z - mean
    indices = bootstrap_indices(n, reps, rng)
    draws = np.array([np.sum(centred[i].mean(axis=0) ** 2) for i in indices]) * n
    return (1.0 + np.count_nonzero(draws >= statistic)) / (reps + 1.0)


def wald_test(x: np.ndarray, lag: int = 1) -> float:
    """p-value of the Wald test of A_lag = 0 with a Newey-West long run covariance."""
    z = antisymmetric_moments(x, lag)
    n = z.shape[0]
    mean = z.mean(axis=0)
    omega = long_run_covariance(z)
    statistic = n * float(mean @ np.linalg.solve(omega, mean))
    return float(stats.chi2.sf(statistic, mean.size))


# --- Moment estimator of Proposition 4(e) ------------------------------------

class Latent(NamedTuple):
    """Latent system implied by Gamma_Y(0..2)."""

    admissible: bool
    share: float  # latent circulation share; nan when not admissible


def moment_estimator(x: np.ndarray) -> Latent:
    """V_X = G1 G2^{-1} G1, Phi = G2 G1^{-1}, N = G0 - V_X (Proposition 4(e)).

    Admissible when the implied covariances are covariances: V_X (symmetrised)
    positive definite and N positive semidefinite. The latent lag one matrix
    Phi V_X equals Gamma_Y(1) identically, which the noise leaves unchanged
    (Proposition 4).
    """
    x = center(x)
    g0, g1, g2 = (autocovariance(x, lag) for lag in (0, 1, 2))
    v = g1 @ np.linalg.solve(g2, g1)
    v = 0.5 * (v + v.T)
    tolerance = -1e-10 * np.trace(g0)
    admissible = (np.linalg.eigvalsh(v).min() > 0
                  and np.linalg.eigvalsh(g0 - v).min() >= tolerance)
    if not admissible:
        return Latent(False, float("nan"))
    return Latent(True, decomposition(v, g1).share)


def moment_bootstrap(x: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[float, float]:
    """(share of admissible block bootstrap replications, median latent share there)."""
    shares = [moment_estimator(x[i]) for i in bootstrap_indices(x.shape[0], reps, rng)]
    valid = [s.share for s in shares if s.admissible]
    return len(valid) / reps, float(np.median(valid)) if valid else float("nan")


def percentile_bound(x: np.ndarray, reps: int, rng: np.random.Generator) -> float:
    """95th percentile of the circulation share over a synchronized stationary bootstrap."""
    draws = [circulation_share(x[i]) for i in bootstrap_indices(x.shape[0], reps, rng)]
    return float(np.quantile(draws, 0.95))


# --- Null and alternative models (Section S4) ---------------------------------

@njit(cache=True)
def _var_path(phi: np.ndarray, start: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    n, d = shocks.shape
    x = np.empty((n + 1, d))
    x[0] = start
    for t in range(n):
        for i in range(d):
            value = shocks[t, i]
            for j in range(d):
                value += phi[i, j] * x[t, j]
            x[t + 1, i] = value
    return x


class FirstOrder(NamedTuple):
    """VAR(1) x_{t+1} = phi x_t + e with residual vectors resampled jointly."""

    phi: np.ndarray
    residuals: np.ndarray  # (n - 1, d), centred
    innovation: np.ndarray  # implied covariance V - phi V phi'
    covariance: np.ndarray  # V


def rescale_residuals(residuals: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Residual vectors linearly mapped to have covariance ``target``."""
    root, _ = sqrt_and_inverse(target)
    _, inverse_root = sqrt_and_inverse(residuals.T @ residuals / residuals.shape[0])
    return residuals @ inverse_root @ root


def first_order_model(x: np.ndarray, coupling: np.ndarray | None = None,
                      rescale: bool = False) -> FirstOrder:
    """First order model from the symmetric part of the sample lag one matrix.

    ``coupling`` is a whitened antisymmetric matrix B added to the dynamics
    (Gamma(1) = S1 + V^{1/2} B V^{1/2}); the residuals are then rescaled to the
    implied innovation covariance.
    """
    x = center(x)
    v = autocovariance(x, 0)
    g1 = autocovariance(x, 1)
    gamma = 0.5 * (g1 + g1.T)
    phi = np.linalg.solve(v, gamma.T).T
    residuals = x[1:] - x[:-1] @ phi.T
    residuals -= residuals.mean(axis=0)
    if coupling is not None:
        root, _ = sqrt_and_inverse(v)
        gamma = gamma + root @ coupling @ root.T
        phi = np.linalg.solve(v, gamma.T).T
    innovation = v - phi @ v @ phi.T
    innovation = 0.5 * (innovation + innovation.T)
    if rescale or coupling is not None:
        residuals = rescale_residuals(residuals, innovation)
    return FirstOrder(phi, residuals, innovation, v)


def simulate_first_order(model: FirstOrder, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, d) path started at a resampled state, after a burn-in."""
    total = n - 1 + 100
    shocks = model.residuals[rng.integers(0, model.residuals.shape[0], size=total)]
    start = shocks[0]
    return _var_path(model.phi, start, shocks)[-n:]


class HigherOrder(NamedTuple):
    """Univariate autoregressions in the eigenbasis of the symmetric whitened lag one
    matrix, with innovations uncorrelated across coordinates."""

    basis: np.ndarray  # V^{1/2} U (coordinates -> observations)
    coefficients: np.ndarray  # (d, AR_NULL_MAX_ORDER), zero beyond the chosen order
    orders: np.ndarray  # chosen order of each coordinate
    residuals: np.ndarray  # (n - pmax, d) centred coordinate residuals
    decorrelated: np.ndarray  # residual vectors with zero cross correlation


def bic_autoregression(y: np.ndarray, max_order: int = config.AR_NULL_MAX_ORDER) -> np.ndarray:
    """OLS autoregressive coefficients (no constant) of the BIC order in 1..max_order,
    compared on a common sample."""
    n = y.size - max_order
    lags = np.column_stack([y[max_order - j:y.size - j] for j in range(1, max_order + 1)])
    target = y[max_order:]
    best_bic, best = np.inf, None
    for p in range(1, max_order + 1):
        beta = np.linalg.lstsq(lags[:, :p], target, rcond=None)[0]
        ssr = float(np.sum((target - lags[:, :p] @ beta) ** 2))
        bic = n * np.log(ssr / n) + p * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, beta
    return best


def higher_order_model(x: np.ndarray) -> HigherOrder:
    """Reversible null model of higher order (Section S4)."""
    x = center(x)
    d = x.shape[1]
    root, inverse_root = sqrt_and_inverse(autocovariance(x, 0))
    m = inverse_root @ autocovariance(x, 1) @ inverse_root.T
    _, vectors = np.linalg.eigh(0.5 * (m + m.T))
    w = x @ inverse_root.T @ vectors
    max_order = config.AR_NULL_MAX_ORDER
    coefficients = np.zeros((d, max_order))
    orders = np.zeros(d, dtype=int)
    residuals = np.empty((x.shape[0] - max_order, d))
    for i in range(d):
        beta = bic_autoregression(w[:, i])
        orders[i] = beta.size
        coefficients[i, :beta.size] = beta
        fitted = sum(beta[j] * w[max_order - j - 1:-j - 1, i] for j in range(beta.size))
        residuals[:, i] = w[max_order:, i] - fitted
    residuals -= residuals.mean(axis=0)
    covariance = residuals.T @ residuals / residuals.shape[0]
    _, inverse = sqrt_and_inverse(covariance)
    decorrelated = residuals @ inverse * np.sqrt(np.diag(covariance))
    return HigherOrder(root @ vectors, coefficients, orders, residuals, decorrelated)


@njit(cache=True)
def _ar_paths(coefficients: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    n, d = shocks.shape
    p = coefficients.shape[1]
    w = np.zeros((n, d))
    for t in range(n):
        for i in range(d):
            value = shocks[t, i]
            for j in range(min(p, t)):
                value += coefficients[i, j] * w[t - 1 - j, i]
            w[t, i] = value
    return w


def simulate_higher_order(model: HigherOrder, n: int, joint: bool,
                          rng: np.random.Generator) -> np.ndarray:
    """(n, d) path; ``joint`` resamples decorrelated residual vectors on common dates,
    otherwise each coordinate is resampled separately."""
    total = n + 100
    source = model.decorrelated if joint else model.residuals
    m, d = source.shape
    if joint:
        shocks = source[rng.integers(0, m, size=total)]
    else:
        shocks = source[rng.integers(0, m, size=(total, d)), np.arange(d)]
    return _ar_paths(model.coefficients, np.ascontiguousarray(shocks))[-n:] @ model.basis.T


def energy_statistic(x: np.ndarray) -> float:
    """Antisymmetric energy E_A of a sample."""
    return sample_decomposition(x).antisymmetric_energy


def first_order_test(x: np.ndarray, reps: int, rng: np.random.Generator,
                     rescale: bool = False) -> float:
    """p-value of E_A under the first order null (jointly resampled residuals)."""
    model = first_order_model(x, rescale=rescale)
    observed = energy_statistic(x)
    draws = np.array([energy_statistic(simulate_first_order(model, x.shape[0], rng))
                      for _ in range(reps)])
    return (1.0 + np.count_nonzero(draws >= observed)) / (reps + 1.0)


def higher_order_test(x: np.ndarray, reps: int, joint: bool,
                      rng: np.random.Generator) -> float:
    """p-value of E_A under the reversible null of higher order."""
    model = higher_order_model(x)
    observed = energy_statistic(x)
    draws = np.array([energy_statistic(simulate_higher_order(model, x.shape[0], joint, rng))
                      for _ in range(reps)])
    return (1.0 + np.count_nonzero(draws >= observed)) / (reps + 1.0)


def null_diagnostics(x: np.ndarray, reps: int, rng: np.random.Generator) -> dict:
    """Stability and covariance fit of the first order null (Section S9)."""
    model = first_order_model(x)
    v = model.covariance
    _, inverse_root = sqrt_and_inverse(v)
    gamma = model.phi @ v
    whitened = inverse_root @ (v - 0.5 * (gamma + gamma.T)) @ inverse_root.T
    speeds = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
    out = {
        "spectral_radius": float(np.abs(np.linalg.eigvals(model.phi)).max()),
        "min_whitened_speed": float(speeds.min()),
        "max_whitened_speed": float(speeds.max()),
        "innovation_min_eigenvalue": float(np.linalg.eigvalsh(model.innovation).min()),
    }
    residual_covariance = model.residuals.T @ model.residuals / model.residuals.shape[0]
    out["residual_vs_implied_innovation"] = float(
        np.linalg.norm(residual_covariance - model.innovation)
        / np.linalg.norm(model.innovation))
    for label, rescale in (("", False), ("_rescaled", True)):
        fitted = first_order_model(x, rescale=rescale)
        total = np.zeros_like(v)
        for _ in range(reps):
            path = center(simulate_first_order(fitted, x.shape[0], rng))
            total += autocovariance(path, 0)
        out["covariance_distance" + label] = float(
            np.linalg.norm(total / reps - v) / np.linalg.norm(v))
    return out


def random_couplings(dimension: int, count: int, rng: np.random.Generator) -> list:
    """Antisymmetric orientations with unit Frobenius norm."""
    couplings = []
    for _ in range(count):
        base = rng.standard_normal((dimension, dimension))
        b = base - base.T
        couplings.append(b / np.linalg.norm(b))
    return couplings


def scaled_coupling(x: np.ndarray, orientation: np.ndarray, share: float) -> np.ndarray:
    """B = orientation scaled so that the population circulation share equals ``share``
    given the fitted symmetric dynamics: ||B||^2 = share / (1 - share) * tr(K^2)."""
    x = center(x)
    _, inverse_root = sqrt_and_inverse(autocovariance(x, 0))
    m = inverse_root @ autocovariance(x, 1) @ inverse_root.T
    k = np.eye(x.shape[1]) - 0.5 * (m + m.T)
    return orientation * np.sqrt(share / (1.0 - share) * np.sum(k * k))


def inversion_quantiles(x: np.ndarray, share: float, orientations: list, samples: int,
                        rng: np.random.Generator) -> list:
    """5% quantile of the estimated share under the first order model with population
    share ``share``, one value per orientation (nan if the model is not stationary)."""
    x = center(x)
    quantiles = []
    for orientation in orientations:
        coupling = scaled_coupling(x, orientation, share) if share > 0 else None
        try:
            model = first_order_model(x, coupling=coupling, rescale=True)
        except np.linalg.LinAlgError:
            quantiles.append(float("nan"))
            continue
        draws = [circulation_share(simulate_first_order(model, x.shape[0], rng))
                 for _ in range(samples)]
        quantiles.append(float(np.quantile(draws, 0.05)))
    return quantiles


def inversion_bound(observed: float, grid: np.ndarray, quantiles: np.ndarray) -> float:
    """Largest grid share not excluded; a share is excluded when the observed estimate
    lies below the 5% quantile for every admissible orientation. nan if all excluded.

    quantiles: (len(grid), orientations).
    """
    quantiles = np.asarray(quantiles, dtype=float)
    excluded = np.array([np.all(observed < row[np.isfinite(row)])
                         and np.isfinite(row).any() for row in quantiles])
    allowed = np.asarray(grid)[~excluded & np.isfinite(quantiles).any(axis=1)]
    return float(allowed.max()) if allowed.size else float("nan")


def principal_components(gaps: np.ndarray, estimation: int,
                         count: int = config.N_COMPONENTS) -> np.ndarray:
    """First ``count`` principal components of gaps standardised with the estimation
    block moments, with loadings from the estimation block (Section 4.4)."""
    gaps = np.asarray(gaps, dtype=float)
    block = gaps[:estimation]
    z = (gaps - block.mean(axis=0)) / block.std(axis=0, ddof=1)
    _, _, vt = np.linalg.svd(z[:estimation], full_matrices=False)
    return center(z @ vt[:count].T)
