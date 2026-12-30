"""Data construction: synthetic designs, gap definition and the market data slices."""

import numpy as np
import pandas as pd
import pytest

from data import data_loader
from data import generate_synthetic as gs
from src import config


@pytest.mark.parametrize("design", ["D1", "D2", "D3", "D4", "D5", "D6", "D7"])
def test_designs_have_unit_variance(rng, design):
    y = gs.simulate_design(design, 100000, rng)
    assert y.var() == pytest.approx(1.0, rel=0.12)


def test_panel_shape_and_common_shocks(rng):
    panel = gs.simulate_panel(0, rng, config.PANEL_COMMON_WEIGHT)
    assert panel.shape == (config.PANEL_LENGTH, config.PANEL_SERIES)
    assert np.corrcoef(panel[:, 0], panel[:, 1])[0, 1] > 0.3
    independent = gs.simulate_panel(0, rng, 0.0)
    assert abs(np.corrcoef(independent[:, 0], independent[:, 1])[0, 1]) < 0.2


def test_circulation_system_has_prescribed_share(rng):
    phi, sigma = gs.circulation_system(5, 0.2, rng)
    antisymmetric = (phi - phi.T) / 2
    energy = np.sum(antisymmetric**2)
    speeds = 1 - np.linalg.eigvalsh((phi + phi.T) / 2)
    np.testing.assert_allclose(speeds, config.VAR_SPEED)
    assert energy / (5 * config.VAR_SPEED**2 + energy) == pytest.approx(0.2)
    np.testing.assert_allclose(phi @ phi.T + sigma, np.eye(5), atol=1e-12)


def test_triangular_parity_gap_is_zero_under_parity():
    usd = {"AUD": 0.7, "CAD": 0.75, "CHF": 1.1, "EUR": 1.2, "GBP": 1.3, "NZD": 0.65,
           "JPY": 0.009, "NOK": 0.11, "PLN": 0.25, "SEK": 0.095}
    closes = {pair: [usd[pair[:3]] if pair.endswith("USD") else 1 / usd[pair[3:]]]
              for pair in config.DOLLAR_PAIRS}
    for cross in config.CROSSES:
        closes[cross] = [usd[cross[:3]] / usd[cross[3:]]]
    gaps = data_loader.fx_gaps(pd.DataFrame(closes))
    np.testing.assert_allclose(gaps.to_numpy(), 0.0, atol=1e-9)


def test_fund_group_name_rule():
    assert data_loader.fund_group("Equity", "SPDR S&P 500 ETF") == "US equity"
    assert data_loader.fund_group("Equity", "SPDR MSCI ACWI ex-US ETF") == "International equity"
    assert data_loader.fund_group("Fixed Income Sector", "Any") == "Fixed income"
    with pytest.raises(data_loader.DataError):
        data_loader.fund_group("Unknown", "x")


@pytest.mark.market_data
def test_fund_slice_properties(etf_slice):
    premium = etf_slice.log_premium
    assert len(premium) == config.SAMPLE_DAYS
    assert premium.notna().all().all()
    assert premium.index[0] == pd.Timestamp(config.SAMPLE_START)
    assert premium.index[-1] == pd.Timestamp(config.SAMPLE_END)
    np.testing.assert_allclose(premium, 1e4 * np.log1p(etf_slice.premium / 100))
    assert (etf_slice.shares > 0).all().all()
    assert etf_slice.info.loc["SPDW", "group"] == "International equity"


@pytest.mark.market_data
def test_currency_slice_properties(fx_slice):
    gaps = fx_slice.gaps
    assert list(gaps.columns) == list(config.CROSSES)
    assert (gaps.index.dayofweek < 5).all()
    assert gaps.abs().median().max() < 100  # parity holds to within 1%
