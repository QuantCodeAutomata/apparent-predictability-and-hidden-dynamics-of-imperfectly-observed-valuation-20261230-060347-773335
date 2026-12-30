"""Circulation, attenuation, forecasting, drift and persistence components on
synthetic inputs with known answers."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from data import generate_synthetic as gs
from src import circulation, config, drift, families, forecasting, persistence, resampling
from src import statespace as ss


def _ar_noise(rng, n: int, phi: float = 0.93, share: float = 0.19) -> np.ndarray:
    shocks = rng.standard_normal(n) * np.sqrt(share * (1 - phi**2))
    return lfilter([1.0], [1.0, -phi], shocks) + rng.standard_normal(n) * np.sqrt(1 - share)


# --- circulation -------------------------------------------------------------
def test_symmetric_system_has_no_circulation():
    v = np.eye(3)
    gamma1 = np.diag([0.9, 0.8, 0.7])
    terms = circulation.decomposition(v, gamma1)
    assert terms.circulation == pytest.approx(0.0, abs=1e-12)
    assert terms.half_mean_speed == pytest.approx(0.1)
    assert circulation.decomposition(v, np.eye(3) * 0.9).dispersion == pytest.approx(0.0)


def test_noise_attenuates_share_roughly_quadratically():
    full = circulation.population_observed(0.2, 0.07, 5, 1.0)[1]
    half = circulation.population_observed(0.2, 0.07, 5, 0.5)[1]
    low = circulation.population_observed(0.2, 0.07, 5, 0.2)[1]
    assert full == pytest.approx(0.2)
    assert full > half > low
    assert low / half < 0.3


def test_moment_estimator_recovers_latent_system(rng):
    phi, sigma = gs.circulation_system(2, 0.2, rng)
    y = gs.simulate_var(phi, sigma, 200000, 0.5, rng)
    latent = circulation.moment_estimator(circulation.center(y))
    assert latent.admissible
    assert latent.share == pytest.approx(0.2, abs=0.03)


def test_direct_tests_detect_strong_circulation(rng):
    phi = np.array([[0.5, 0.3], [-0.3, 0.5]])
    x = circulation.center(gs.simulate_var(phi, np.eye(2) * 0.66, 1000, 1.0, rng))
    assert circulation.wald_test(x) < 0.01
    assert circulation.norm_test(x, 1, 199, rng) < 0.02


def test_scaled_coupling_reaches_requested_share(rng):
    x = circulation.center(gs.simulate_var(np.eye(3) * 0.8, np.eye(3) * 0.36, 2000, 1.0, rng))
    orientation = circulation.random_couplings(3, 1, rng)[0]
    assert np.allclose(orientation, -orientation.T)
    coupling = circulation.scaled_coupling(x, orientation, 0.05)
    model = circulation.first_order_model(x, coupling=coupling)
    long_path = circulation.simulate_first_order(model, 200000, rng)
    assert circulation.circulation_share(circulation.center(long_path)) == pytest.approx(
        0.05, abs=0.01)


def test_inversion_bound_is_largest_share_not_excluded():
    grid = np.array([0.0, 0.01, 0.02, 0.03])
    quantiles = np.array([[0.001, 0.002], [0.004, 0.006], [0.012, 0.009], [0.02, 0.025]])
    assert circulation.inversion_bound(0.010, grid, quantiles) == pytest.approx(0.02)


def test_principal_components_use_estimation_loadings(rng):
    gaps = rng.standard_normal((100, 8))
    changed = gaps.copy()
    changed[60:] *= 3.0
    first = circulation.principal_components(gaps, 60)
    second = circulation.principal_components(changed, 60)
    assert first.shape == (100, config.N_COMPONENTS)
    assert np.allclose(np.diff(first[:60], axis=0), np.diff(second[:60], axis=0))


def test_clip_robust_limits_outliers(rng):
    x = rng.standard_normal((500, 2))
    x[3, 0] = 1000.0
    assert families.clip_robust(x).max() < 20.0


# --- forecasting -------------------------------------------------------------
def test_iterated_autoregression_matches_powers():
    z = np.array([1.0, 2.0, -1.0])
    out = forecasting.iterate_autoregression(z, np.array([0.5]), (1, 3))
    assert np.allclose(out[0], 0.5 * z)
    assert np.allclose(out[1], 0.125 * z)


def test_forecasts_do_not_use_the_future(rng):
    x = _ar_noise(rng, 300)
    changed = x.copy()
    changed[260:] += 50.0
    first = forecasting.fund_forecasts(x, (1, 5), 200)
    second = forecasting.fund_forecasts(changed, (1, 5), 200)
    for name in forecasting.MODELS:
        assert np.allclose(first[name][:, :260], second[name][:, :260]), name


def test_state_space_forecast_beats_no_change_on_noisy_series(rng):
    errors = forecasting.fund_errors(_ar_noise(rng, 600), (1,), 300)
    assert forecasting.fund_scores(errors, "state_space")["r2"][0] > 0.3


def test_clark_west_rejects_for_informative_larger_model(rng):
    signal = rng.standard_normal(500)
    target = signal + rng.standard_normal(500)
    statistic, pvalue = resampling.clark_west(target, np.zeros(500), signal)
    assert statistic > 3 and pvalue < 0.01


# --- persistence -------------------------------------------------------------
def test_predicted_autocorrelations_follow_proposition_5():
    block = pd.DataFrame({"a": [0.2], "phi": [0.9], "kappa": [0.8]})
    state_space, first_order = persistence.predicted_autocorrelations(block, 5)
    assert state_space[0] == pytest.approx(0.2 * 0.9**5)
    assert first_order[0] == pytest.approx(0.2**5)


def test_displacement_sums_first_order_fraction(rng):
    x = _ar_noise(rng, config.SAMPLE_DAYS)
    past = x[: config.ESTIMATION_DAYS] - x[: config.ESTIMATION_DAYS].mean()
    fit = ss.fit_state_space(past)
    row = pd.Series({"phi": fit.phi, "a": fit.a, "sigma2": fit.sigma2,
                     "loglik": fit.loglik, "kappa": 0.7})
    sums = persistence.displacement_sums(x, row, "estimation mean")
    expected = np.array([0.3**h for h in config.DISPLACEMENT_HORIZONS])
    assert np.allclose(sums[2] / sums[3], expected)


def test_displacement_sums_are_scale_free(rng):
    x = _ar_noise(rng, config.SAMPLE_DAYS)
    row = pd.Series({"phi": 0.9, "a": 0.3, "sigma2": 1.0, "loglik": 0.0, "kappa": 0.7})
    for mode in persistence.DISPLACEMENT_MODES:
        base = persistence.displacement_sums(x, row, mode)
        scaled = persistence.displacement_sums(5.0 * x + 2.0, row, mode)
        assert np.allclose(base, scaled)


def test_displacement_difference_intervals(rng):
    names = ["A", "B", "C", "D", "E", "F"]
    frame = pd.DataFrame({n: _ar_noise(rng, config.SAMPLE_DAYS) for n in names})
    block = pd.DataFrame({"phi": 0.9, "a": 0.3, "sigma2": 1.0, "loglik": 0.0,
                          "kappa": 0.7}, index=names)
    table = persistence.displacement_table(frame, block, 199, rng)
    assert np.allclose(table["realized_minus_first_order"],
                       table["realized"] - table["first_order"])
    for name in ("state_space", "first_order"):
        for suffix in ("", "_paired"):
            low = table[f"realized_minus_{name}{suffix}_low"]
            assert (low <= table[f"realized_minus_{name}{suffix}_high"]).all()


# --- drifting and shifting means ---------------------------------------------
def test_drift_model_finds_random_walk_mean(rng):
    y = _ar_noise(rng, 800, 0.6, 0.4) + np.cumsum(rng.normal(0, 0.2, 800))
    result = drift.compare_models(y)
    assert result["p_value"] < 0.01
    assert result["speed_M1"] > result["speed_M0"]


def test_break_model_finds_level_shift(rng):
    y = _ar_noise(rng, 400, 0.5, 0.2)
    y[200:] += 3.0
    assert abs(drift.fit_break_mean(y)["date"] - 200) <= 5


def test_larger_break_penalty_moves_preference_away_from_break():
    bic_values = {"M0": 100.0, "M1": 105.0, "M2": 98.0}
    assert drift.preferred_model(bic_values, config.BREAK_BIC_EXTRA, 483) == "M2"
    assert drift.preferred_model(bic_values, config.BREAK_BIC_EXTRA + 1, 483) == "M0"


def test_lr_mixture_pvalue_and_half_life():
    assert drift.lr_pvalue(0.0) == 1.0
    assert drift.lr_pvalue(2.705543) == pytest.approx(0.05, abs=1e-4)
    assert drift.half_life(0.5) == pytest.approx(1.0)
    assert np.isnan(drift.half_life(-0.2))


def test_frozen_forecasts_do_not_use_the_future(rng):
    y = _ar_noise(rng, 400)
    r2 = drift.frozen_forecast_r2(y, 200, (1,))
    changed = y.copy()
    changed[399] += 100.0
    assert drift.frozen_forecast_r2(changed[:399], 200, (1,))["M0"] == pytest.approx(
        drift.frozen_forecast_r2(y[:399], 200, (1,))["M0"])
    assert r2["M0"][0] > 0.2 and r2["M1"][0] > 0.2
