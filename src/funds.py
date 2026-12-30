"""Fund level estimation, testing and selection on the premium panel (Sections 4.2, 5.3).

Every series argument is a (days,) or (days, funds) array of log premiums in basis
points; NaN marks an observation treated as missing.
"""

import hashlib
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from data.data_loader import CACHE_DIR, EtfPanel
from src import config, inference
from src import statespace as ss
from src.parallel import parallel_map, rng_for

_TEST_KEY = 40


def premium_frame(panel: EtfPanel, exclude_date: str | None = None) -> pd.DataFrame:
    """Log premium panel with ``exclude_date`` (if given) set to missing."""
    frame = panel.log_premium.copy()
    if exclude_date is not None:
        stamp = pd.Timestamp(exclude_date)
        assert stamp in frame.index, f"{exclude_date} is not a sample day"
        frame.loc[stamp] = np.nan
    return frame


def apparent_speed(y: np.ndarray) -> float:
    """kappa = 1 - rho_1, with rho_1 over the adjacent pairs that are observed."""
    return 1.0 - inference.autocorrelation_observed(y, 1)


def stationarity(y: np.ndarray) -> tuple[float, float]:
    """(ADF p-value, KPSS p-value) with a constant; lag selection by statsmodels
    defaults (AIC for ADF, automatic bandwidth for KPSS), not specified in the paper."""
    z = np.asarray(y, dtype=float)
    z = z[np.isfinite(z)]
    adf_p = adfuller(z, regression="c", autolag="AIC")[1]
    with warnings.catch_warnings():
        # KPSS p-values outside the tabulated range are reported at its bounds.
        warnings.simplefilter("ignore")
        kpss_p = kpss(z, regression="c", nlags="auto")[1]
    return float(adf_p), float(kpss_p)


def fund_test(y: np.ndarray, reps: int, method: str, key: tuple) -> dict:
    """Estimate both models and the bootstrap p-value of a = 1; returns the null
    distribution of the likelihood ratio for reuse."""
    z = inference.demean(y)
    lr, state_space, ar1 = inference.lr_statistic(y)
    null = inference.null_distribution(z, reps, rng_for(*key), method)
    adf_p, kpss_p = stationarity(y)
    fit = state_space
    return {
        "phi": fit.phi, "a": fit.a, "sigma2": fit.sigma2, "loglik": fit.loglik,
        "ar1_phi": ar1.phi, "ar1_sigma2": ar1.sigma2, "ar1_loglik": ar1.loglik,
        "lr": lr, "pvalue": inference.bootstrap_pvalue(lr, null),
        "kappa": apparent_speed(y), "sd": float(np.nanstd(y, ddof=1)),
        "adf_p": adf_p, "kpss_p": kpss_p, "null": null,
    }


def add_selection(table: pd.DataFrame) -> pd.DataFrame:
    """BY rejections over all funds, the set with 0 < phi < 1 and derived quantities."""
    table = table.copy()
    table["rejected"] = inference.benjamini_yekutieli(table["pvalue"].to_numpy())
    table["in_set"] = table["rejected"] & (table["phi"] > 0) & (table["phi"] < 1)
    table["latent_speed"] = 1.0 - table["phi"]
    table["ratio"] = table["kappa"] / table["latent_speed"]
    table["transient_share"] = [ss.transient_share(p, a) for p, a in zip(table.phi, table.a)]
    table["compatible"] = (table["adf_p"] < config.TEST_LEVEL) & (
        table["kpss_p"] >= config.TEST_LEVEL)
    return table


def run_tests(frame: pd.DataFrame, reps: int = config.FUND_BOOT, method: str = "resample",
              group: pd.Series | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Test every fund of ``frame``; returns the per fund table (index ticker) and
    the (funds, reps) null likelihood ratios. Results are cached outside the
    repository, keyed by the data and the settings."""
    values = np.ascontiguousarray(frame.to_numpy(dtype=float))
    digest = hashlib.sha256(
        values.tobytes() + f"{list(frame.columns)}{reps}{method}{config.SEED}"
        f"{config.PHI_GRID.tolist()}{config.A_GRID.tolist()}".encode()).hexdigest()[:20]
    cache = CACHE_DIR / f"tests-{digest}.npz"
    table_cache = CACHE_DIR / f"tests-{digest}.csv"
    if cache.exists() and table_cache.exists():
        table = pd.read_csv(table_cache, index_col=0)
        null = np.load(cache)["null"]
    else:
        tasks = [(values[:, j], reps, method, (_TEST_KEY, j, values.shape[0]))
                 for j in range(values.shape[1])]
        results = parallel_map(fund_test, tasks)
        null = np.stack([r.pop("null") for r in results])
        table = pd.DataFrame(results, index=frame.columns)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, null=null)
        table.to_csv(table_cache)
    table = add_selection(table)
    if group is not None:
        table["group"] = group.reindex(table.index)
    return table, null


def set_medians(table: pd.DataFrame, mask: pd.Series | np.ndarray) -> dict:
    """Medians of Table 5, Panel B, over the funds selected by ``mask``."""
    sub = table[np.asarray(mask)]
    return {
        "funds": len(sub),
        "apparent": sub["kappa"].median(),
        "latent": sub["latent_speed"].median(),
        "ratio": sub["ratio"].median(),
        "signal_pct": 100 * sub["a"].median(),
        "transient_pct": 100 * sub["transient_share"].median(),
    }


def selections(panel: EtfPanel, exclude_date: str | None = None,
               method: str = "resample") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(full sample table, estimation block table); ``in_set`` marks the full sample
    set and the ex ante set respectively."""
    frame = premium_frame(panel, exclude_date)
    full, _ = run_tests(frame, method=method, group=panel.info["group"])
    block, _ = run_tests(frame.iloc[: config.ESTIMATION_DAYS], method=method,
                         group=panel.info["group"])
    return full, block
