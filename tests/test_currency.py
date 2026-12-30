"""Tests of the currency gap analysis on synthetic series with known properties."""

import numpy as np
import pytest

from data import data_loader
from src import config, currency


def test_estimation_days_match_the_paper_split():
    assert currency.estimation_days(config.FX_DAYS_PAPER) == config.FX_ESTIMATION_DAYS


def test_robust_scale_matches_gaussian_standard_deviation(rng):
    assert currency.robust_scale(rng.normal(0.0, 2.0, 20000)) == pytest.approx(2.0, rel=0.05)


def test_white_gap_has_half_kappa_benchmark_out_of_sample(rng):
    row = currency.gap_analysis(rng.normal(size=1200), 0)
    assert row["kappa"] == pytest.approx(1.0, abs=0.08)
    assert row["predicted_half_kappa"] == pytest.approx(0.5, abs=0.05)
    assert row["realized_r2"] == pytest.approx(0.5, abs=0.05)
    assert row["transient_share"] > 0.9 or row["transient_share"] == 0.0


def test_positive_control_attributes_added_noise_to_transient_part(rng):
    result = currency.positive_control(rng.normal(size=1500), 0, 1.0)
    assert result["attributed"] == pytest.approx(1.0, abs=0.15)


def test_apparent_speed_draws_allow_missing_values(rng):
    values = rng.normal(size=(500, 2))
    values[::7, 1] = np.nan
    draws = currency.apparent_speed_draws(values, 50)
    assert draws.shape == (50, 2)
    assert np.isfinite(draws).all()
    assert np.allclose(draws.mean(axis=0), 1.0, atol=0.15)


@pytest.mark.market_data
def test_currency_gaps_are_small_and_fast_correcting(fx_slice: data_loader.FxData):
    gaps = fx_slice.gaps.dropna()
    assert gaps.shape[1] == 17
    assert gaps.abs().median().median() < 10.0
    kappa = currency.apparent_speed_draws(gaps.to_numpy(), 50).mean(axis=0)
    assert np.median(kappa) > 0.7
