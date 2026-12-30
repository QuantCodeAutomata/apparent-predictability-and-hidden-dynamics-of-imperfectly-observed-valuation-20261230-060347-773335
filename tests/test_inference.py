"""Bootstrap test of a = 1, resampling schemes and intervals."""

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import inference as inf


def test_wild_null_keeps_residuals_at_their_dates(rng):
    z = inf.demean(rng.standard_normal(80))
    simulated = inf.simulate_null(z, 0.4, "wild", rng)
    residuals = z[1:] - 0.4 * z[:-1]
    residuals -= residuals.mean()
    shocks = simulated[1:] - 0.4 * simulated[:-1]
    np.testing.assert_allclose(np.abs(shocks), np.abs(residuals))


def test_block_indices_form_consecutive_blocks(rng):
    index = inf.block_indices(1000, 20, rng)
    consecutive = np.mean(np.diff(index) % 1000 == 1)
    assert 0.9 < consecutive < 0.99
    assert index.min() >= 0 and index.max() < 1000


def test_test_rejects_transient_noise_and_not_ar1(rng):
    noisy = gs.simulate_design("D2", 1000, rng)
    assert inf.lr_test(noisy, 99, rng).pvalue <= 0.02
    pure = gs.simulate_design("D1", 500, rng)
    assert inf.lr_test(pure, 99, rng).pvalue > 0.05


def test_benjamini_yekutieli_is_stricter_than_unadjusted():
    pvalues = np.array([0.001, 0.02, 0.04, 0.3, 0.9])
    rejected = inf.benjamini_yekutieli(pvalues)
    assert rejected.tolist() == [True, False, False, False, False]


def test_wilson_interval_contains_proportion():
    low, high = inf.wilson_interval(8, 200)
    assert 0 < low < 0.04 < high < 0.1


def test_latent_speed_interval_covers_truth_on_long_series(rng):
    y = gs.simulate_design("D2", 2000, rng)
    state_space, _ = inf.estimate(y)
    low, high = inf.latent_speed_interval(y, state_space, 50, rng)
    assert low < 0.07 < high


def test_unknown_bootstrap_method_raises(rng):
    with pytest.raises(ValueError):
        inf.simulate_null(rng.standard_normal(10), 0.1, "other", rng)
