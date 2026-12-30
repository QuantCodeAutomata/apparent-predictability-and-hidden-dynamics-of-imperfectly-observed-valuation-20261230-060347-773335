"""State space estimator: exact likelihood, recovery, filter and bootstrap inversion."""

import numpy as np
import pytest
from scipy.linalg import toeplitz
from scipy.stats import multivariate_normal

from data import generate_synthetic as gs
from src import config
from src import statespace as ss


def _exact_loglik(y: np.ndarray, phi: float, a: float, sigma2: float) -> float:
    """Gaussian log density with autocovariance a phi^h (h > 0), variance sigma2."""
    acov = a * phi ** np.arange(y.size)
    acov[0] = 1.0
    return multivariate_normal(mean=np.zeros(y.size), cov=sigma2 * toeplitz(acov)).logpdf(y)


@pytest.mark.parametrize("phi,a", [(0.9, 0.3), (-0.5, 0.7), (0.5, 1.0), (0.99, 0.05)])
def test_kalman_likelihood_matches_exact_gaussian_density(rng, phi, a):
    y = rng.standard_normal(60)
    acov = a * phi ** np.arange(y.size)
    acov[0] = 1.0
    sigma2 = y @ np.linalg.solve(toeplitz(acov), y) / y.size
    assert ss.loglik(y, phi, a) == pytest.approx(_exact_loglik(y, phi, a, sigma2), abs=1e-8)


def test_recovers_persistent_and_transient_components(rng):
    y = gs.simulate_design("D2", 20000, rng)
    fit = ss.fit_state_space(y - y.mean())
    assert fit.phi == pytest.approx(config.D2_PHI, abs=0.02)
    assert fit.a == pytest.approx(config.D2_SHARE, abs=0.03)


def test_state_space_nests_ar1(rng):
    y = gs.simulate_design("D1", 500, rng)
    z = y - y.mean()
    ar1 = ss.fit_ar1(z)
    assert ss.fit_state_space(z).loglik >= ar1.loglik - 1e-9
    assert ar1.phi == pytest.approx(np.corrcoef(z[:-1], z[1:])[0, 1], abs=0.02)


def test_filter_uses_no_future_observations(rng):
    y = rng.standard_normal(100)
    fit = ss.Fit(0.9, 0.3, 1.0, 0.0)
    changed = y.copy()
    changed[60:] += 5.0
    full, altered = ss.kalman_filter(y, fit), ss.kalman_filter(changed, fit)
    np.testing.assert_allclose(full.persistent[:60], altered.persistent[:60])
    np.testing.assert_allclose(full.predicted[:61], altered.predicted[:61])


def test_rebuild_from_own_errors_returns_series(rng):
    y = rng.standard_normal(200)
    fit = ss.Fit(0.8, 0.4, 1.3, 0.0)
    np.testing.assert_allclose(ss.rebuild_from_errors(ss.standardized_errors(y, fit), fit), y)


def test_transient_share_of_daily_change():
    assert ss.transient_share(0.93, 0.19) == pytest.approx(0.81 / (1 - 0.19 * 0.93))
    assert ss.transient_share(-0.2, 0.5) == 0.0
    assert ss.transient_share(0.5, 1.0) == 0.0


def test_forecast_decays_with_phi():
    fit = ss.Fit(0.9, 0.5, 1.0, 0.0)
    np.testing.assert_allclose(ss.forecast(np.array([2.0]), fit, 3), [2.0 * 0.9**3])


def test_degenerate_series_is_rejected():
    with pytest.raises(AssertionError):
        ss.fit_state_space(np.array([1.0]))
    with pytest.raises(AssertionError):
        ss.fit_ar1(np.array([1.0, np.nan, 2.0]))
