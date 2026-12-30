"""Filtered components and the regressions that confront them with observations
outside the estimation (Sections 4.4, 5.3; Table 6)."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config, inference
from src import statespace as ss


def components(frame: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(filtered persistent component, transient remainder) in basis points for the
    funds of ``table``; NaN where the premium is missing."""
    persistent, transient = {}, {}
    for ticker, row in table.iterrows():
        z = inference.demean(frame[ticker].to_numpy())
        fit = ss.Fit(row["phi"], row["a"], row["sigma2"], row["loglik"])
        filtered = ss.kalman_filter(z, fit).persistent
        filtered = np.where(np.isnan(z), np.nan, filtered)
        persistent[ticker] = filtered
        transient[ticker] = z - filtered
    return (pd.DataFrame(persistent, index=frame.index),
            pd.DataFrame(transient, index=frame.index))


def creation_panel(shares: pd.DataFrame, persistent: pd.DataFrame, transient: pd.DataFrame,
                   horizon: int, exclude_date: str | None = None) -> pd.DataFrame:
    """Long panel for one horizon: forward change of log shares outstanding (percent),
    the two components standardized within fund and the lagged daily change.

    With ``exclude_date``, observations on that date and forward windows ending on it
    are dropped.
    """
    frames = []
    for ticker in persistent.columns:
        log_shares = 100.0 * np.log(shares[ticker].astype(float))
        data = pd.DataFrame({
            "change": log_shares.shift(-horizon) - log_shares,
            "lagged_change": log_shares - log_shares.shift(1),
            "persistent": (persistent[ticker] - persistent[ticker].mean())
                          / persistent[ticker].std(),
            "transient": (transient[ticker] - transient[ticker].mean())
                         / transient[ticker].std(),
        })
        if exclude_date is not None:
            position = data.index.get_loc(pd.Timestamp(exclude_date))
            data = data.drop(data.index[[position - horizon, position]])
        data = data.dropna()
        data["ticker"] = ticker
        data["date"] = data.index
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def creation_regression(panel: pd.DataFrame) -> dict:
    """Fund fixed effects (within transformation) with standard errors clustered by
    date (statsmodels cluster covariance)."""
    names = ["persistent", "transient", "lagged_change"]
    columns = ["change", *names]
    within = panel[columns] - panel.groupby("ticker")[columns].transform("mean")
    dates = pd.factorize(panel["date"])[0]
    result = sm.OLS(within["change"], within[names]).fit(
        cov_type="cluster", cov_kwds={"groups": dates})
    cov = result.cov_params()
    difference = result.params["persistent"] - result.params["transient"]
    se = np.sqrt(cov.loc["persistent", "persistent"] + cov.loc["transient", "transient"]
                 - 2.0 * cov.loc["persistent", "transient"])
    return {
        "funds": panel["ticker"].nunique(), "observations": len(panel),
        "persistent": result.params["persistent"], "persistent_t": result.tvalues["persistent"],
        "transient": result.params["transient"], "transient_t": result.tvalues["transient"],
        "difference_t": difference / se,
    }


def _slope(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """(slope, R^2) of a univariate regression with intercept on complete pairs."""
    data = pd.concat([y, x], axis=1).dropna().to_numpy()
    cov = np.cov(data, rowvar=False)
    slope = cov[0, 1] / cov[1, 1]
    return float(slope), float(cov[0, 1] ** 2 / (cov[0, 0] * cov[1, 1]))


def market_regressions(persistent: pd.DataFrame, transient: pd.DataFrame,
                       benchmark_nav: pd.Series) -> pd.DataFrame:
    """Per fund slopes of each component (bp) on the benchmark NAV return (bp)."""
    returns = 1e4 * benchmark_nav.astype(float).pct_change()
    rows = {}
    for ticker in persistent.columns:
        same_t, r2_t = _slope(transient[ticker], returns)
        next_t, _ = _slope(transient[ticker], returns.shift(1))
        same_p, r2_p = _slope(persistent[ticker], returns)
        rows[ticker] = {
            "transient_same_day": same_t, "transient_r2_pct": 100 * r2_t,
            "transient_previous_day": next_t,
            "persistent_same_day": same_p, "persistent_r2_pct": 100 * r2_p,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def dispersion_regression(component: pd.DataFrame, net_assets: pd.DataFrame,
                          info: pd.DataFrame) -> pd.DataFrame:
    """Cross fund regression of log s.d. of a component on group indicators, log mean
    total net assets and log number of holdings, HC1 standard errors (statsmodels)."""
    funds = component.columns
    groups = info.loc[funds, "group"]
    design = pd.DataFrame({
        name: (groups == name).astype(float) for name in config.GROUPS[1:]
    }, index=funds)
    design["log_net_assets"] = np.log(net_assets[funds].astype(float).mean())
    design["log_holdings"] = np.log(info.loc[funds, "holdings"].astype(float))
    design = sm.add_constant(design)
    target = np.log(component.std())
    complete = design.notna().all(axis=1)
    result = sm.OLS(target[complete], design[complete]).fit(cov_type="HC1")
    return pd.DataFrame({
        "term": result.params.index, "coefficient": result.params.to_numpy(),
        "t": result.tvalues.to_numpy(), "funds": int(complete.sum()),
        "r2": result.rsquared,
    })
