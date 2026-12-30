"""Market data of the experiments (paper Section 4.1).

1. State Street fund data: premium/discount, NAV, shares outstanding, total net
   assets and holdings from the public archive daggerok/SPDR at the pinned commit.
2. Currency closes: daily bars of 10 dollar rates and 17 crosses from the QuantX
   Dataloader (Massive forex data) and, before Massive forex history starts,
   Yahoo Finance.

Caches are written outside the repository (``VALUATION_GAPS_CACHE``).
"""

import io
import json
import os
import tarfile
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from src import config

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
ARCHIVE_URL = "https://codeload.github.com/daggerok/SPDR/tar.gz/" + config.DATA_COMMIT
CACHE_DIR = Path(os.environ.get(
    "VALUATION_GAPS_CACHE", Path(tempfile.gettempdir()) / "valuation_gaps_cache"))
RETRY_STATUSES = {429, 500, 502, 503, 504}


class DataError(RuntimeError):
    """Missing credentials, failed download, or data not in the expected schema."""


class EtfPanel(NamedTuple):
    """Fund panel over the sample trading days (rows) and complete funds (columns)."""

    premium: pd.DataFrame  # premium/discount pi_t, percent
    log_premium: pd.DataFrame  # x_t = 1e4 log(1 + pi_t / 100), basis points
    shares: pd.DataFrame  # shares outstanding
    nav: pd.DataFrame  # net asset value per share, USD
    net_assets: pd.DataFrame  # total net assets, USD
    info: pd.DataFrame  # per fund: name, category, group, holdings


class FxData(NamedTuple):
    """Triangular parity gaps of the 17 crosses, in basis points (days x crosses)."""

    gaps: pd.DataFrame
    closes: pd.DataFrame
    sources: dict


def _get(url: str, **kwargs) -> requests.Response:
    for attempt in range(4):
        response = requests.request(kwargs.pop("method", "GET"), url, timeout=900, **kwargs)
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(5 * 2**attempt)
    if response.status_code != 200:
        raise DataError(f"request failed with HTTP {response.status_code}")
    return response


# --- State Street archive ----------------------------------------------------

def _wanted(name: str) -> bool:
    parts = name.split("/")
    if len(parts) < 4 or parts[1:3] != ["api", "spdr"]:
        return False
    if parts[3] == "index.json":
        return True
    if parts[3] != "funds" or len(parts) != 7:
        return False
    return parts[5] in ("premium-discount", "history") or (
        parts[5] == "holdings" and parts[6] == "001.json")


def archive_dir() -> Path:
    """Directory with the needed files of the pinned archive, downloaded once."""
    root = CACHE_DIR / f"spdr-{config.DATA_COMMIT[:12]}"
    if (root / "index.json").exists():
        return root
    partial = root.with_name(root.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    with requests.get(ARCHIVE_URL, stream=True, timeout=900) as response:
        if response.status_code != 200:
            raise DataError(f"archive download failed with HTTP {response.status_code}")
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and _wanted(member.name):
                    target = partial.joinpath(*member.name.split("/")[3:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.extractfile(member).read())
    if not (partial / "index.json").exists():
        raise DataError("archive has no api/spdr/index.json")
    partial.rename(root)
    return root


def _table(fund_dir: Path, kind: str) -> pd.DataFrame:
    rows = []
    for page in sorted((fund_dir / kind).glob("*.json")):
        rows += json.loads(page.read_text())["rows"]
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame.index = pd.to_datetime(frame.pop("Date"), format="%d-%b-%Y", errors="coerce")
    frame = frame[frame.index.notna()].apply(pd.to_numeric, errors="coerce")
    return frame[~frame.index.duplicated()].sort_index().loc[
        config.SAMPLE_START:config.SAMPLE_END]


def fund_group(category: str, name: str) -> str:
    """Asset class group from the provider category and the fund name."""
    if category == "Fixed Income Sector":
        return "Fixed income"
    if category in ("Alternative Sector", "Multi-Asset"):
        return "Alternative and multi-asset"
    if category != "Equity":
        raise DataError(f"unknown provider category: {category}")
    international = any(part in name for part in config.INTERNATIONAL_NAME_RULE)
    return "International equity" if international else "US equity"


def load_etf_panel(funds: list[str] | None = None) -> EtfPanel:
    """Panel of the funds with complete premium histories over the sample.

    ``funds`` restricts the panel to a subset of tickers (used for reduced tests).
    """
    root = archive_dir()
    listing = {f["ticker"]: f for f in json.loads((root / "index.json").read_text())["funds"]}
    tickers = sorted(listing) if funds is None else sorted(funds)
    premium = {}
    for ticker in tickers:
        table = _table(root / "funds" / ticker, "premium-discount")
        if not table.empty:
            premium[ticker] = table["Premium/Discount"]
    premium = pd.DataFrame(premium).dropna(how="all")
    complete = list(premium.columns[premium.notna().all()])
    premium = premium[complete]
    if funds is None and len(premium) != config.SAMPLE_DAYS:
        raise DataError(f"expected {config.SAMPLE_DAYS} trading days, got {len(premium)}")
    history = {t: _table(root / "funds" / t, "history") for t in complete}
    series = {
        column: pd.DataFrame({t: history[t][column] for t in complete}).reindex(premium.index)
        for column in ("NAV", "Shares Outstanding", "Total Net Assets")
    }
    info = []
    for ticker in complete:
        entry = listing[ticker]
        holdings_file = root / "funds" / ticker / "holdings" / "001.json"
        holdings = (json.loads(holdings_file.read_text()).get("totalRows")
                    if holdings_file.exists() else None)
        info.append({"ticker": ticker, "name": entry["name"], "category": entry["category"],
                     "group": fund_group(entry["category"], entry["name"]),
                     "holdings": holdings if holdings else np.nan})
    return EtfPanel(
        premium=premium,
        log_premium=1e4 * np.log1p(premium / 100.0),
        shares=series["Shares Outstanding"],
        nav=series["NAV"],
        net_assets=series["Total Net Assets"],
        info=pd.DataFrame(info).set_index("ticker"),
    )


# --- Currency closes ---------------------------------------------------------

def _dataloader_headers() -> dict:
    load_dotenv()
    keys = os.environ.get("DATALOADER_API_KEY"), os.environ.get("MASSIVE_API_KEY")
    if not all(keys):
        raise DataError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {"Authorization": f"Bearer {keys[0]}", "X-Massive-Api-Key": keys[1]}


def _dataloader_closes(pairs: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily closes of Massive forex pairs, indexed by the UTC bar date."""
    headers = _dataloader_headers()
    body = {"tickers": [f"C:{p}" for p in pairs], "timeframe": "1d", "start_date": start,
            "end_date": end, "source": "massive", "price_decimals": 8}
    # Market data: QuantX Dataloader — https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    result = _get(f"{API_ROOT}/fetch-ohlcvs", method="POST", json=body,
                  headers=headers).json()["result"]
    failed = [d["ticker"] for d in result.get("ticker_details", []) if d.get("error")]
    if failed:
        raise DataError(f"tickers failed to load: {failed}")
    auth = {"Authorization": headers["Authorization"]}
    if result.get("data_stored"):
        export = _get(f"{API_ROOT}/save-dataframe", method="POST", headers=auth, json={
            "result_id": result["result_id"], "ticker": "fx", "dataset_name": "ohlcv",
            "timeframe": "1d", "start_date": start, "end_date": end,
            "file_format": "csv", "data_kind": "ohlcv"}).json()
        link = _get(f"{API_ROOT}/artifacts/{export['result']['artifact_id']}/download",
                    headers=auth).json()
        wide = pd.read_csv(io.BytesIO(_get(link["result"]["url"]).content))
    else:
        wide = pd.DataFrame(result["ohlcv_df"]["rows"])
    wide.columns = [c.lower() for c in wide.columns]
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    index = pd.DatetimeIndex(stamps.dt.tz_localize(None)).normalize()
    closes = {}
    for pair in pairs:
        column = f"c:{pair.lower()}_close"
        if column not in wide.columns:
            raise DataError(f"no close column for {pair}")
        closes[pair] = wide[column].to_numpy(dtype=float)
    return pd.DataFrame(closes, index=index)


def _yahoo_symbol(pair: str) -> str:
    # Yahoo quotes currencies per dollar as "XXX=X" with the longest history.
    return f"{pair[3:]}=X" if pair.startswith("USD") else f"{pair}=X"


def _yahoo_closes(pairs: list[str], start: str, end: str) -> pd.DataFrame:
    symbols = [_yahoo_symbol(p) for p in pairs]
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    data = yf.download(symbols, start=start, end=end_exclusive, progress=False,
                       auto_adjust=False)
    if data.empty:
        raise DataError("Yahoo Finance returned no currency data")
    closes = data["Close"][symbols]
    closes.columns = pairs
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None).normalize()
    return closes


def fx_gaps(closes: pd.DataFrame) -> pd.DataFrame:
    """g_t = 1e4 [log X^AB - (log S^A - log S^B)], S = dollar price of a currency."""
    dollar_price = {}
    for pair in config.DOLLAR_PAIRS:
        if pair.endswith("USD"):
            dollar_price[pair[:3]] = np.log(closes[pair])
        else:
            dollar_price[pair[3:]] = -np.log(closes[pair])
    gaps = {
        cross: 1e4 * (np.log(closes[cross]) - (dollar_price[cross[:3]] - dollar_price[cross[3:]]))
        for cross in config.CROSSES
    }
    return pd.DataFrame(gaps)


def load_fx_closes(start: str = config.FX_START, end: str = config.FX_END) -> FxData:
    """Closes and gaps on weekdays: Yahoo before Massive forex history, Massive after."""
    pairs = list(config.CROSSES) + list(config.DOLLAR_PAIRS)
    cache = CACHE_DIR / f"fx-{start}-{end}.csv.gz"
    if cache.exists():
        closes = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        massive_start = max(start, config.FX_MASSIVE_START)
        closes = _dataloader_closes(pairs, massive_start, end)
        if start < config.FX_MASSIVE_START:
            last_yahoo = pd.Timestamp(config.FX_MASSIVE_START) - pd.Timedelta(days=1)
            early = _yahoo_closes(pairs, start, last_yahoo.strftime("%Y-%m-%d"))
            closes = pd.concat([early, closes])
        closes = closes[(closes.index.dayofweek < 5)].sort_index()
        closes = closes[~closes.index.duplicated()].where(lambda c: c > 0)
        cache.parent.mkdir(parents=True, exist_ok=True)
        closes.to_csv(cache)
    sources = {
        "massive": f"{max(start, config.FX_MASSIVE_START)} to {end}",
        "yahoo": (f"{start} to before {config.FX_MASSIVE_START}"
                  if start < config.FX_MASSIVE_START else "not used"),
    }
    return FxData(gaps=fx_gaps(closes).dropna(how="all"), closes=closes, sources=sources)
