"""Currency parity gaps: transient decomposition, linear benchmark out of sample and
positive control with added noise (Sections 4.1, 4.4, 5.6; Table S11)."""

import numpy as np

from src import config, inference, resampling
from src import statespace as ss
from src.funds import apparent_speed, stationarity
from src.parallel import rng_for

_TEST_KEY = 110
_APPARENT_KEY = 111
_CONTROL_KEY = 112


def estimation_days(n: int) -> int:
    """Length of the estimation block, in the proportion of Section 4.1."""
    return int(round(n * config.FX_ESTIMATION_DAYS / config.FX_DAYS_PAPER))


def robust_scale(y: np.ndarray) -> float:
    """1.4826 times the median absolute deviation (estimator not named in the paper)."""
    return float(1.4826 * np.median(np.abs(y - np.median(y))))


def apparent_speed_draws(values: np.ndarray, reps: int) -> np.ndarray:
    """(reps, series) apparent speeds under a synchronized stationary bootstrap of
    adjacent day pairs; ``values`` is (days, series) with NaN where missing."""
    rng = rng_for(_APPARENT_KEY)
    mean = np.nanmean(values, axis=0)
    z = values - mean
    lead, lag = z[1:], z[:-1]
    index = resampling.bootstrap_indices(len(lead), reps, rng)
    draws = np.empty((reps, values.shape[1]))
    for r, i in enumerate(index):
        a, b = lead[i], lag[i]
        both = np.isfinite(a) & np.isfinite(b)
        product = np.where(both, a * b, 0.0).sum(axis=0) / both.sum(axis=0)
        variance = np.nanmean(z[i] ** 2, axis=0)
        draws[r] = 1.0 - product / variance
    return draws


def gap_analysis(y: np.ndarray, index: int) -> dict:
    """One row of Table S11 for a gap series without missing values."""
    y = np.asarray(y, dtype=float)
    assert np.isfinite(y).all(), "gap series must not contain missing values"
    split = estimation_days(y.size)
    z = inference.demean(y)
    test = inference.lr_test(y, config.FX_BOOT, rng_for(_TEST_KEY, index))
    fit = test.state_space
    kappa = apparent_speed(y)
    adf_p, kpss_p = stationarity(y)

    centred = y - y[:split].mean()
    past = centred[:split]
    rho_1 = resampling.autocorrelation(past, 1)
    state_space, _ = inference.estimate(past)
    persistent = ss.kalman_filter(centred - past.mean(), state_space).persistent
    target, now = centred[split + 1:], centred[split:-1]
    linear = rho_1 * now
    model = state_space.phi * persistent[split:-1] + past.mean()
    change = np.sum((target - now) ** 2)
    linear_error = np.sum((target - linear) ** 2)
    model_error = np.sum((target - model) ** 2)
    _, cw_p = resampling.clark_west(target, linear, model)
    return {
        "days": y.size, "estimation_days": split, "sd_bp": float(np.std(y, ddof=1)),
        "robust_scale_bp": robust_scale(y), "median_abs_bp": float(np.median(np.abs(y))),
        "kappa": kappa, "predicted_half_kappa": (1.0 - rho_1) / 2.0,
        "realized_r2": float(1.0 - linear_error / change),
        "pvalue": test.pvalue, "phi": fit.phi, "a": fit.a,
        "transient_share": ss.transient_share(fit.phi, fit.a),
        "adf_p": adf_p, "kpss_p": kpss_p,
        "state_space_gain_pct": float(100 * (linear_error - model_error) / change),
        "clark_west_p": cw_p, "variance": float(np.var(z)),
    }


def positive_control(y: np.ndarray, index: int, ratio: float) -> dict:
    """Add white noise of variance ``ratio`` * Var(y) in several draws; the increase
    of the estimated transient variance (1 - a) sigma2 relative to the noise added."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    base = ss.fit_state_space(inference.demean(y))
    added = ratio * np.var(y)
    ratios, shifts = [], []
    for draw in range(config.POSITIVE_CONTROL_DRAWS):
        rng = rng_for(_CONTROL_KEY, index, int(round(100 * ratio)), draw)
        noisy = y + rng.normal(0.0, np.sqrt(added), y.size)
        fit = ss.fit_state_space(inference.demean(noisy))
        increase = (1.0 - fit.a) * fit.sigma2 - (1.0 - base.a) * base.sigma2
        ratios.append(increase / added)
        shifts.append(fit.phi - base.phi)
    return {"attributed": float(np.median(ratios)),
            "phi_change": float(np.median(np.abs(shifts)))}


