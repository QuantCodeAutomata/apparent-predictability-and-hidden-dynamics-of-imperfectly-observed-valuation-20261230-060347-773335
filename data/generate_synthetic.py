"""Simulated data of the controlled systems (paper Section 4.3).

All univariate processes have variance one in population.
"""

import numpy as np
from arch.univariate import GARCH, ConstantMean, StudentsT
from scipy.signal import lfilter

from src import config


def _shocks(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Unit variance innovations: Gaussian, Student t(5) or GARCH(1,1)-t(5) (arch)."""
    if kind == "gaussian":
        return rng.standard_normal(n)
    if kind == "student":
        scale = np.sqrt((config.T_DF - 2) / config.T_DF)
        return rng.standard_t(config.T_DF, size=n) * scale
    if kind == "garch":
        model = ConstantMean()
        model.volatility = GARCH(p=1, q=1)
        model.distribution = StudentsT(seed=np.random.default_rng(rng.integers(2**63)))
        omega = 1.0 - config.GARCH_ALPHA - config.GARCH_BETA
        params = np.array([0.0, omega, config.GARCH_ALPHA, config.GARCH_BETA, config.T_DF])
        return model.simulate(params, n, burn=0)["data"].to_numpy()
    raise ValueError(f"unknown innovation kind: {kind}")


def ar1_process(innovations: np.ndarray, phi: float, variance: float) -> np.ndarray:
    """AR(1) with stationary variance ``variance`` driven by unit variance shocks."""
    scale = np.sqrt(variance * (1.0 - phi**2))
    return lfilter([1.0], [1.0, -phi], scale * innovations)


def switching_level(n: int, probability: float, variance: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Two-state Markov level switching with the given probability per period."""
    switches = rng.random(n) < probability
    switches[0] = rng.random() < 0.5
    state = np.cumsum(switches) % 2
    return np.sqrt(variance) * (2.0 * state - 1.0)


def simulate_design(design: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """One series of the controlled processes D1-D7 of Section 4.3."""
    total = n + config.BURN_IN
    persistent_share = config.D2_SHARE
    noise_variance = 1.0 - persistent_share
    if design in ("D1", "D7"):
        y = ar1_process(_shocks(total, "gaussian" if design == "D1" else "garch", rng),
                        config.D1_PHI, 1.0)
    elif design in ("D2", "D6"):
        kind = "gaussian" if design == "D2" else "garch"
        y = (ar1_process(_shocks(total, kind, rng), config.D2_PHI, persistent_share)
             + np.sqrt(noise_variance) * _shocks(total, kind, rng))
    elif design == "D3":
        y = sum(ar1_process(_shocks(total, "gaussian", rng), phi, variance)
                for phi, variance in zip(config.D3_PHIS, config.D3_VARIANCES))
        y = y + np.sqrt(1.0 - sum(config.D3_VARIANCES)) * rng.standard_normal(total)
    elif design == "D4":
        y = (switching_level(total, config.D4_SWITCH, persistent_share, rng)
             + np.sqrt(noise_variance) * rng.standard_normal(total))
    elif design == "D5":
        y = (ar1_process(_shocks(total, "gaussian", rng), config.D2_PHI, persistent_share)
             + ar1_process(_shocks(total, "gaussian", rng), config.D5_NOISE_PHI,
                           noise_variance))
    else:
        raise ValueError(f"unknown design: {design}")
    return y[config.BURN_IN:]


def simulate_null_design(phi: float, kind: str, n: int,
                         rng: np.random.Generator) -> np.ndarray:
    """AR(1) null of the size study with Gaussian, t(5) or GARCH-t(5) innovations."""
    total = n + config.BURN_IN
    return ar1_process(_shocks(total, kind, rng), phi, 1.0)[config.BURN_IN:]


def simulate_alternative(design: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Alternatives of the power study (Section 4.3).

    "white_0.05"/"white_0.19": persistent AR(1) of that signal share plus white noise;
    "rw_white": random walk mean plus white noise; "rw_ar": random walk mean plus
    AR(1); "two_ar": two persistent components without white noise.
    """
    total = n + config.BURN_IN
    if design.startswith("white_"):
        share = float(design.split("_")[1])
        y = (ar1_process(rng.standard_normal(total), config.ALT_PHI, share)
             + np.sqrt(1.0 - share) * rng.standard_normal(total))
        return y[config.BURN_IN:]
    if design in ("rw_white", "rw_ar"):
        mean = np.cumsum(np.sqrt(config.RW_INNOVATION_VAR) * rng.standard_normal(n))
        if design == "rw_white":
            return mean + rng.standard_normal(n)
        return mean + ar1_process(rng.standard_normal(total), config.RW_AR_PHI,
                                  1.0)[config.BURN_IN:]
    if design == "two_ar":
        y = sum(ar1_process(rng.standard_normal(total), phi, variance)
                for phi, variance in zip(config.TWO_PHIS, config.TWO_VARIANCES))
        return y[config.BURN_IN:]
    raise ValueError(f"unknown alternative: {design}")


def simulate_panel(n_alternatives: int, rng: np.random.Generator,
                   common_weight: float) -> np.ndarray:
    """(PANEL_LENGTH, PANEL_SERIES) panel with GARCH-t shocks and a common shock.

    The first ``n_alternatives`` columns carry a persistent component plus a
    transient one (signal share ALT_SHARES[1]); the others are AR(1) series.
    ``common_weight`` is the variance share of the shock common to all series.
    """
    total = config.PANEL_LENGTH + config.BURN_IN
    weight = common_weight
    assert 0.0 <= weight <= 1.0
    common = _shocks(total, "garch", rng)
    common_noise = _shocks(total, "garch", rng)
    share = config.ALT_SHARES[1]
    panel = np.empty((config.PANEL_LENGTH, config.PANEL_SERIES))
    for j in range(config.PANEL_SERIES):
        shock = np.sqrt(weight) * common + np.sqrt(1 - weight) * _shocks(total, "garch", rng)
        if j < n_alternatives:
            noise = (np.sqrt(weight) * common_noise
                     + np.sqrt(1 - weight) * _shocks(total, "garch", rng))
            y = ar1_process(shock, config.ALT_PHI, share) + np.sqrt(1 - share) * noise
        else:
            y = ar1_process(shock, config.D1_PHI, 1.0)
        panel[:, j] = y[config.BURN_IN:]
    return panel


def circulation_system(dimension: int, latent_share: float,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(Phi, Sigma) of a VAR(1) with identity covariance, symmetric speed VAR_SPEED in
    every direction and an antisymmetric coupling of the given circulation share.

    With whitened speeds all equal to kappa, the share is
    ||B||^2 / (d kappa^2 + ||B||^2); B is a random antisymmetric orientation.
    """
    kappa = config.VAR_SPEED
    base = rng.standard_normal((dimension, dimension))
    antisymmetric = base - base.T
    energy = latent_share / (1.0 - latent_share) * dimension * kappa**2
    antisymmetric *= np.sqrt(energy) / np.linalg.norm(antisymmetric)
    phi = (1.0 - kappa) * np.eye(dimension) + antisymmetric
    sigma = np.eye(dimension) - phi @ phi.T
    assert np.linalg.eigvalsh(sigma).min() > 0, "innovation covariance not positive definite"
    return phi, sigma


def simulate_var(phi: np.ndarray, sigma: np.ndarray, n: int, signal_share: float,
                 rng: np.random.Generator) -> np.ndarray:
    """(n, d) observed series Y = X + eps with eps white of covariance
    (1 - a) / a times the latent covariance (identity)."""
    dimension = phi.shape[0]
    burn = config.BURN_IN
    shocks = rng.standard_normal((n + burn, dimension)) @ np.linalg.cholesky(sigma).T
    x = np.empty((n + burn, dimension))
    state = rng.standard_normal(dimension)
    for t in range(n + burn):
        state = phi @ state + shocks[t]
        x[t] = state
    noise_sd = np.sqrt((1.0 - signal_share) / signal_share)
    return x[burn:] + noise_sd * rng.standard_normal((n, dimension))
