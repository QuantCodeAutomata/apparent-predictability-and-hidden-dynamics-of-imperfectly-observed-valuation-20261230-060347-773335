"""Alternative specifications of the persistent component (Sections 4.2, 5.3, S3):
two persistent components, estimation within windows and the test of the
autocorrelation restriction of Proposition 3(c)."""

import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import arma_acovf

from src import config, inference
from src import statespace as ss


def two_components(y: np.ndarray) -> dict:
    """Two persistent components plus white noise through the exact ML fit of the
    ARMA(2,2) reduced form (statsmodels ARIMA), mapped into components.

    With gamma(k) = V1 phi1^k + V2 phi2^k for k >= 1 the mapping is admissible when the
    autoregressive roots are real and below one and V1, V2 and the white variance are
    non negative.
    """
    z = inference.demean(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notes of the optimiser
        fit = ARIMA(z, order=(2, 0, 2), trend="n").fit()
    ar, ma = fit.arparams, fit.maparams
    sigma2 = fit.params[-1]
    out = {"admissible": False, "bic": float(fit.bic), "transient_share": np.nan,
           "white_share": np.nan, "latent_speed": np.nan}
    roots = np.roots([1.0, -ar[0], -ar[1]])
    if np.iscomplexobj(roots) and np.abs(roots.imag).max() > 1e-10:
        return out
    phi = np.real(roots)
    if np.abs(phi).max() >= 1.0 or abs(phi[0] - phi[1]) < 1e-8:
        return out
    gamma = arma_acovf(np.r_[1.0, -ar], np.r_[1.0, ma], nobs=3, sigma2=sigma2)
    variances = np.linalg.solve(np.vstack([phi, phi**2]), gamma[1:])
    white = gamma[0] - variances.sum()
    if variances.min() < 0 or white < 0:
        return out
    daily = 2.0 * (gamma[0] - gamma[1])  # mean squared daily change
    contribution = 2.0 * variances * (1.0 - phi)
    fast = np.abs(phi) < config.SLOW_COMPONENT_CUTOFF
    out.update(
        admissible=True,
        white_share=float(2.0 * white / daily),
        transient_share=float((2.0 * white + contribution[fast].sum()) / daily),
        latent_speed=float(1.0 - phi.max()),
    )
    return out


def window_estimate(y: np.ndarray) -> dict:
    """Model of Proposition 3(c) in one window with its own mean.

    The model is admissible when 0 < phi < 1 and a white component is present
    (a < 1); at a = 1 the fit is a first order autoregression.
    """
    z = inference.demean(y)
    fit = ss.fit_state_space(z)
    admissible = ss.is_admissible(fit.phi) and fit.a < 1.0
    return {
        "admissible": admissible,
        "transient_share": ss.transient_share(fit.phi, fit.a),
        "latent_speed": 1.0 - fit.phi if admissible else np.nan,
        "apparent_speed": 1.0 - inference.autocorrelation_observed(z, 1),
    }


def restriction_statistic(z: np.ndarray, phi: float) -> float:
    """rho(2)/rho(1) - phi, zero under the restriction of Proposition 3(c)."""
    return (inference.autocorrelation_observed(z, 2)
            / inference.autocorrelation_observed(z, 1) - phi)


def restriction_test(y: np.ndarray, reps: int, rng: np.random.Generator) -> float:
    """Two sided bootstrap p-value of the restriction rho(2)/rho(1) = phi.

    The paper does not specify the statistic: rho(2)/rho(1) - phi_hat is referred to
    its distribution under the fitted state space model (resampled standardized
    prediction errors, parameters re-estimated in each replication).
    """
    z = inference.demean(y)
    fit = ss.fit_state_space(z)
    observed = restriction_statistic(z, fit.phi)
    errors = ss.standardized_errors(z, fit)
    errors = errors[np.isfinite(errors)]
    errors = errors - errors.mean()
    draws = np.empty(reps)
    for b in range(reps):
        path = inference.demean(ss.rebuild_from_errors(
            errors[rng.integers(0, errors.size, size=z.size)], fit))
        draws[b] = restriction_statistic(path, ss.fit_state_space(path).phi)
    centre = draws.mean()
    exceed = np.count_nonzero(np.abs(draws - centre) >= abs(observed - centre))
    return float((1.0 + exceed) / (reps + 1.0))
