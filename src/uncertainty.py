"""Resampling of the whole panel: fixed set schemes and the complete procedure
(Section 4.2; Supplementary Section S2, Table S5)."""

import numpy as np
import pandas as pd

from src import config, inference
from src import statespace as ss
from src.parallel import parallel_map, rng_for
from src.resampling import bootstrap_indices

SCHEMES = ("innovations", "gaussian", "block")
_SCHEME_KEY = 41
_PROCEDURE_KEY = 42


def panel_errors(values: np.ndarray, fits: list) -> np.ndarray:
    """(days, funds) standardized one step prediction errors of the fitted models,
    centred fund by fund; a missing observation has a zero error."""
    errors = np.zeros_like(values)
    for j, fit in enumerate(fits):
        z = inference.demean(values[:, j])
        e = ss.standardized_errors(z, fit)
        observed = np.isfinite(e)
        errors[observed, j] = e[observed] - e[observed].mean()
    return errors


def _fit_panel(values: np.ndarray) -> list:
    """(phi, apparent speed, transient share) of every column."""
    rows = []
    for j in range(values.shape[1]):
        z = inference.demean(values[:, j])
        fit = ss.fit_state_space(z)
        kappa = 1.0 - inference.autocorrelation_observed(z, 1)
        rows.append((fit.phi, kappa, ss.transient_share(fit.phi, fit.a)))
    return rows


def _fixed_set_replication(values: np.ndarray, fits: list, errors: np.ndarray,
                           scheme: str, rep: int) -> np.ndarray:
    """(funds, 3) estimates of one rebuilt panel."""
    rng = rng_for(_SCHEME_KEY, SCHEMES.index(scheme), rep)
    n, d = values.shape
    if scheme == "block":
        index = bootstrap_indices(n, 1, rng)[0]
        sample = values[index]
    else:
        if scheme == "innovations":
            draws = errors[rng.integers(0, n, size=n)]
        else:
            draws = rng.standard_normal((n, d))
        sample = np.empty((n, d))
        for j, fit in enumerate(fits):
            path = inference.model_bootstrap_series(values[:, j], fit, draws[:, j])
            path[np.isnan(values[:, j])] = np.nan
            sample[:, j] = path
    return np.array(_fit_panel(sample))


def fixed_set(values: np.ndarray, scheme: str, reps: int) -> dict:
    """Bootstrap distribution of the set medians with the set of funds held fixed."""
    values = np.ascontiguousarray(values, dtype=float)
    fits = [ss.fit_state_space(inference.demean(values[:, j])) for j in range(values.shape[1])]
    errors = panel_errors(values, fits)
    draws = np.stack(parallel_map(
        _fixed_set_replication,
        [(values, fits, errors, scheme, rep) for rep in range(reps)], chunksize=8))
    speeds = 1.0 - draws[:, :, 0]
    medians = np.median(speeds, axis=1)
    estimate = float(np.median([1.0 - f.phi for f in fits]))
    low, high = np.quantile(medians, [0.025, 0.975])
    kappa = np.quantile(np.median(draws[:, :, 1], axis=1), [0.025, 0.975])
    transient = np.quantile(np.median(draws[:, :, 2], axis=1), [0.025, 0.975])
    return {
        "scheme": scheme, "replications": reps, "funds": values.shape[1],
        "latent_estimate": estimate, "latent_center": float(np.median(medians)),
        "latent_low": float(low), "latent_high": float(high),
        "basic_low": float(2 * estimate - high), "basic_high": float(2 * estimate - low),
        "apparent_low": float(kappa[0]), "apparent_high": float(kappa[1]),
        "transient_low_pct": float(100 * transient[0]),
        "transient_high_pct": float(100 * transient[1]),
        "fund_latent_se": float(np.median(speeds.std(axis=0, ddof=1))),
    }


def _procedure_replication(means: np.ndarray, models: list, errors: np.ndarray,
                           nulls: np.ndarray, missing: np.ndarray, original: np.ndarray,
                           rep: int) -> dict:
    """One replication of the complete procedure, selection included."""
    rng = rng_for(_PROCEDURE_KEY, rep)
    n, d = errors.shape
    draws = errors[rng.integers(0, n, size=n)]
    pvalues = np.empty(d)
    estimates = np.empty((d, 4))  # phi, a, apparent speed, transient share
    for j, fit in enumerate(models):
        path = means[j] + ss.rebuild_from_errors(draws[:, j], fit)
        path[missing[:, j]] = np.nan
        z = inference.demean(path)
        ar1 = ss.fit_ar1(z)
        model = ss.fit_state_space(z, ar1)
        lr = max(2.0 * (model.loglik - ar1.loglik), 0.0)
        pvalues[j] = inference.bootstrap_pvalue(lr if lr > 1e-8 else 0.0, nulls[j])
        estimates[j] = (model.phi, model.a, 1.0 - inference.autocorrelation_observed(z, 1),
                        ss.transient_share(model.phi, model.a))
    selected = (inference.benjamini_yekutieli(pvalues)
                & (estimates[:, 0] > 0) & (estimates[:, 0] < 1))
    union = np.count_nonzero(selected | original)
    out = {"funds": int(selected.sum()),
           "jaccard": np.count_nonzero(selected & original) / union if union else np.nan}
    chosen = estimates[selected]
    out["latent"] = float(np.median(1.0 - chosen[:, 0])) if selected.any() else np.nan
    out["apparent"] = float(np.median(chosen[:, 2])) if selected.any() else np.nan
    out["transient_pct"] = float(100 * np.median(chosen[:, 3])) if selected.any() else np.nan
    return out


def complete_procedure(values: np.ndarray, table: pd.DataFrame, nulls: np.ndarray,
                       reps: int = config.UNCERTAINTY_REPS) -> pd.DataFrame:
    """Replications of estimation, tests and selection on regenerated panels.

    Every fund is generated from its fitted state space model where admissible and
    from its AR(1) otherwise, with standardized errors resampled on common dates;
    ``nulls`` holds the null likelihood ratios simulated once for the observed funds
    (Section 4.2). ``table`` is the per fund table of ``funds.run_tests``.
    """
    values = np.ascontiguousarray(values, dtype=float)
    models = []
    for row in table.itertuples():
        if 0.0 < row.phi < 1.0:
            models.append(ss.Fit(row.phi, row.a, row.sigma2, row.loglik))
        else:
            models.append(ss.Fit(row.ar1_phi, 1.0, row.ar1_sigma2, row.ar1_loglik))
    errors = panel_errors(values, models)
    means = np.nanmean(values, axis=0)
    original = table["in_set"].to_numpy(dtype=bool)
    missing = np.isnan(values)
    rows = parallel_map(
        _procedure_replication,
        [(means, models, errors, nulls, missing, original, rep) for rep in range(reps)],
        chunksize=4)
    return pd.DataFrame(rows)
