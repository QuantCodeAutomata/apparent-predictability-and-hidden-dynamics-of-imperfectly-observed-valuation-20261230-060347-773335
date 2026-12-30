"""Shared fixtures. Market data is loaded once per session on a reduced slice."""

import os

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from data import data_loader

SLICE_FUNDS = ["SPY", "XLK", "XLE", "XLF", "SPDW", "SPEM", "BIL", "SPTL", "JNK", "SPAB",
               "GLD", "RWR"]


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: needs market data and API keys")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


@pytest.fixture(scope="session")
def etf_slice(request) -> data_loader.EtfPanel:
    """A few funds of the panel, cached in pytest's cache directory."""
    load_dotenv()
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY is not set: market data tests are skipped")
    cache = request.config.cache.mkdir("etf_slice")
    path = cache / "panel.pkl"
    if path.exists():
        return data_loader.EtfPanel(*pd.read_pickle(path))
    panel = data_loader.load_etf_panel(SLICE_FUNDS)
    pd.to_pickle(tuple(panel), path)
    return panel


@pytest.fixture(scope="session")
def fx_slice(request) -> data_loader.FxData:
    """One year of currency closes and gaps."""
    load_dotenv()
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set: market data tests skipped")
    cache = request.config.cache.mkdir("fx_slice")
    path = cache / "fx.pkl"
    if path.exists():
        return data_loader.FxData(*pd.read_pickle(path))
    fx = data_loader.load_fx_closes("2022-01-01", "2022-12-31")
    pd.to_pickle(tuple(fx), path)
    return fx
