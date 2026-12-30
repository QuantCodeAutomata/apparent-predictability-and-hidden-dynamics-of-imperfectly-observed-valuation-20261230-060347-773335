"""Frozen out of sample forecasts and their comparison (Sections 4.4, 5.5, S2;
Table 7 and Table S2).

All parameters come from the estimation block and are held fixed. ``forecasts``
arrays are (horizons, days): the entry (k, t) is the forecast of x_{t+h_k} made at
day t.
"""

import warnings

import numpy as np
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src import config, inference, resampling
from src import statespace as ss
from src.circulation import bic_autoregression

MODELS = ("no_change", "mean", "ar1", "ar_bic", "arma11", "local_level", "state_space")
BENCHMARKS = ("linear", "ar2")  # forecasts of Section S2


def iterate_autoregression(z: np.ndarray, coefficients: np.ndarray,
                           horizons: tuple) -> np.ndarray:
    """Iterated h step forecasts of a zero mean autoregression from every day."""
    order, n = len(coefficients), len(z)
    state = np.zeros((n, order))  # state[t, i] = z_{t-i}
    for i in range(order):
        state[i:, i] = z[: n - i]
    out = np.empty((len(horizons), n))
    for h in range(1, max(horizons) + 1):
        step = state @ coefficients
        state = np.column_stack([step, state[:, :-1]])
        if h in horizons:
            out[horizons.index(h)] = step
    return out


def yule_walker(z: np.ndarray, order: int) -> np.ndarray:
    """Autoregressive coefficients from the sample autocorrelations."""
    rho = np.array([resampling.autocorrelation(z, lag) for lag in range(order + 1)])
    rows = np.arange(order)
    return np.linalg.solve(rho[np.abs(rows[:, None] - rows[None, :])], rho[1:])


def _arma_forecasts(z: np.ndarray, split: int, horizons: tuple) -> np.ndarray:
    """Unrestricted ARMA(1,1) by exact ML (statsmodels SARIMAX)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(z[:split], order=(1, 0, 1)).fit(disp=False)
        prediction = np.asarray(fit.apply(z).predict(start=0, end=len(z)))
    phi = fit.params[0]
    return np.stack([phi ** (h - 1) * prediction[1:] for h in horizons])


def _local_level_forecasts(z: np.ndarray, split: int, horizons: tuple) -> np.ndarray:
    """Random walk level plus noise by exact ML (statsmodels UnobservedComponents);
    the forecast at every horizon is the filtered level."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = UnobservedComponents(z[:split], level="llevel").fit(disp=False)
        level = UnobservedComponents(z, level="llevel").filter(fit.params).filtered_state[0]
    return np.tile(level, (len(horizons), 1))


def fund_forecasts(x: np.ndarray, horizons: tuple = config.FORECAST_HORIZONS,
                   split: int = config.ESTIMATION_DAYS) -> dict:
    """Forecasts of every model and benchmark for one fund, in the units of x."""
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x[:split])
    z = x - mean
    past = z[:split]
    assert np.isfinite(z).all(), "forecast comparison needs a complete series"
    state_space, ar1 = inference.estimate(past)
    persistent = ss.kalman_filter(z, state_space).persistent
    powers = lambda rho: np.array([rho ** h for h in horizons])[:, None]
    deviations = {
        "mean": np.zeros((len(horizons), len(x))),
        "ar1": powers(ar1.phi) * z,
        "ar_bic": iterate_autoregression(z, bic_autoregression(past, config.AR_MAX_ORDER),
                                         horizons),
        "arma11": _arma_forecasts(z, split, horizons),
        "local_level": _local_level_forecasts(z, split, horizons),
        "state_space": powers(state_space.phi) * persistent,
        "linear": powers(resampling.autocorrelation(past, 1)) * z,
        "ar2": iterate_autoregression(z, yule_walker(past, 2), horizons),
    }
    forecasts = {name: mean + values for name, values in deviations.items()}
    forecasts["no_change"] = np.tile(x, (len(horizons), 1))
    return forecasts


def fund_errors(x: np.ndarray, horizons: tuple = config.FORECAST_HORIZONS,
                split: int = config.ESTIMATION_DAYS) -> dict:
    """Per horizon errors of one fund.

    Returns {model: {"errors": (horizons, origins) of the evaluation block with NaN
    past the sample, "variance": mean squared error in the estimation block,
    "forecast": the evaluation forecasts}} and "target" (horizons, origins).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    target = np.full((len(horizons), n), np.nan)
    for k, h in enumerate(horizons):
        target[k, : n - h] = x[h:]
    out = {"target": target[:, split:]}
    for name, forecast in fund_forecasts(x, horizons, split).items():
        error = target - forecast
        variance = np.array([np.mean(error[k, : split - h] ** 2)
                             for k, h in enumerate(horizons)])
        out[name] = {"errors": error[:, split:], "variance": variance,
                     "forecast": forecast[:, split:]}
    return out


def fund_scores(errors: dict, model: str) -> dict:
    """Per horizon R^2 of Eq. (13), mean absolute error and mean Gaussian log score."""
    error, variance = errors[model]["errors"], errors[model]["variance"][:, None]
    change = errors["no_change"]["errors"]
    log_score = -0.5 * (np.log(2.0 * np.pi * variance) + error ** 2 / variance)
    return {
        "r2": 1.0 - np.nansum(error ** 2, axis=1) / np.nansum(change ** 2, axis=1),
        "mae": np.nanmean(np.abs(error), axis=1),
        "log_score": np.nanmean(log_score, axis=1),
    }


def loss_differences(rival: np.ndarray, reference: np.ndarray, change: np.ndarray,
                     reps: int, rng: np.random.Generator) -> dict:
    """Median across funds of (MSE rival - MSE reference) as a percentage of the mean
    squared change, with a synchronized block bootstrap of the evaluation origins.

    rival, reference, change: (funds, origins) errors at one horizon.
    """
    complete = np.isfinite(change).all(axis=0)
    difference = rival[:, complete] ** 2 - reference[:, complete] ** 2
    scale = change[:, complete] ** 2
    per_fund = difference.sum(axis=1) / scale.sum(axis=1)
    draws = resampling.bootstrap_indices(difference.shape[1], reps, rng)
    medians = np.array([np.median(difference[:, i].sum(axis=1) / scale[:, i].sum(axis=1))
                        for i in draws])
    low, high = resampling.percentile_interval(medians)
    return {"median_pct": 100 * np.median(per_fund), "low_pct": 100 * low,
            "high_pct": 100 * high, "positive_pct": 100 * np.mean(per_fund > 0)}


def linear_benchmark(values: np.ndarray, reps: int, rng: np.random.Generator,
                     keep: np.ndarray | None = None,
                     split: int = config.ESTIMATION_DAYS) -> dict:
    """Predicted kappa/2 (estimation block) against the realized R^2 of the frozen
    linear forecast, fund by fund, with synchronized block bootstrap draws.

    values: (days, funds). ``keep`` selects the evaluation transitions that enter.
    Returns "predicted", "realized" (funds,) and their (reps, funds) draws.
    """
    mean = values[:split].mean(axis=0)
    z = values - mean
    lead, lag = z[1:split], z[: split - 1]
    ahead, now = z[split + 1:], z[split:-1]
    if keep is not None:
        ahead, now = ahead[keep], now[keep]

    def statistics(i: np.ndarray, j: np.ndarray) -> tuple:
        rho = (lead[i] * lag[i]).sum(axis=0) / (0.5 * (lead[i] ** 2 + lag[i] ** 2)).sum(axis=0)
        change = ((ahead[j] - now[j]) ** 2).sum(axis=0)
        return (1.0 - rho) / 2.0, 1.0 - ((ahead[j] - rho * now[j]) ** 2).sum(axis=0) / change

    rho_1 = np.array([resampling.autocorrelation(column, 1) for column in z[:split].T])
    predicted = (1.0 - rho_1) / 2.0
    realized = 1.0 - ((ahead - rho_1 * now) ** 2).sum(axis=0) / ((ahead - now) ** 2).sum(axis=0)
    estimation = resampling.bootstrap_indices(len(lead), reps, rng)
    evaluation = resampling.bootstrap_indices(len(now), reps, rng)
    draws = [statistics(i, j) for i, j in zip(estimation, evaluation)]
    return {"predicted": predicted, "realized": realized,
            "predicted_draws": np.stack([d[0] for d in draws]),
            "realized_draws": np.stack([d[1] for d in draws])}


def benchmark_row(bench: dict, groups: np.ndarray, mask: np.ndarray) -> dict:
    """One universe of Table S2: rank correlation and Theil-Sen slope with basic 95%
    intervals, median realized minus predicted with percentile intervals."""
    def summary(predicted: np.ndarray, realized: np.ndarray) -> dict:
        p, r = predicted[mask], realized[mask]
        out = {"rank_correlation": stats.spearmanr(p, r).statistic,
               "slope": stats.theilslopes(r, p)[0],
               "difference_all": np.median(r - p)}
        for label, group in (("us_equity", "US equity"), ("fixed_income", "Fixed income")):
            members = groups[mask] == group
            out[f"difference_{label}"] = np.median((r - p)[members])
        return out

    point = summary(bench["predicted"], bench["realized"])
    draws = [summary(p, r) for p, r in zip(bench["predicted_draws"], bench["realized_draws"])]
    row = {"funds": int(mask.sum())}
    for name, value in point.items():
        low, high = resampling.percentile_interval(np.array([d[name] for d in draws]))
        if name in ("rank_correlation", "slope"):
            low, high = 2 * value - high, 2 * value - low
        row.update({name: value, f"{name}_low": low, f"{name}_high": high})
    return row
