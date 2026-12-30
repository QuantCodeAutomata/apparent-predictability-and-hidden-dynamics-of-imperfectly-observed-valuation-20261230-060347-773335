"""Out of sample persistence of the premium: the horizon profile of autocorrelations
(Proposition 5, Section 5.4) and large displacements (Sections 4.4, 5.7).

``block`` is the per fund table estimated on the estimation block (columns phi, a,
sigma2, loglik, kappa); ``frame`` is the (days, funds) log premium panel.
"""

import numpy as np
import pandas as pd

from src import config, inference
from src import statespace as ss

DISPLACEMENT_MODES = ("estimation mean", "evaluation mean", "evaluation mean, same dates")


def predicted_autocorrelations(block: pd.DataFrame, horizon: int) -> tuple:
    """(a phi^h, rho_1^h) per fund, Proposition 5(b)."""
    state_space = block["a"] * block["phi"] ** horizon
    first_order = (1.0 - block["kappa"]) ** horizon
    return state_space.to_numpy(), first_order.to_numpy()


def horizon_profile(frame: pd.DataFrame, block: pd.DataFrame, reps: int,
                    rng: np.random.Generator) -> pd.DataFrame:
    """Realized evaluation block autocorrelations of the funds in ``block`` against
    both predictions.

    The interval of the cross sectional median comes from a synchronized stationary
    block bootstrap: blocks of dates, common to all funds, pick the pairs
    (t, t + h), so that the lag structure within a pair is preserved.
    """
    values = frame[block.index].to_numpy()[config.ESTIMATION_DAYS:]
    n = values.shape[0]
    z = np.nan_to_num(values - np.nanmean(values, axis=0))
    observed = np.isfinite(values).astype(float)
    draws = [inference.block_indices(n, config.BLOCK_LENGTH, rng) for _ in range(reps)]
    rows = []
    for h in config.HORIZONS:
        realized = np.array([inference.autocorrelation_observed(values[:, j], h)
                             for j in range(values.shape[1])])
        products = z[h:] * z[:-h]
        pairs = observed[h:] * observed[:-h]
        medians = np.empty(reps)
        for i, idx in enumerate(draws):
            start = idx[idx < n - h]
            numerator = products[start].sum(axis=0) / pairs[start].sum(axis=0) * (n - h)
            denominator = (z[idx] ** 2).sum(axis=0) / observed[idx].sum(axis=0) * n
            medians[i] = np.median(numerator / denominator)
        state_space, first_order = predicted_autocorrelations(block, h)
        closer = np.abs(realized - state_space) < np.abs(realized - first_order)
        rows.append({
            "horizon": h, "funds": len(block),
            "realized": np.median(realized),
            "realized_low": np.quantile(medians, 0.025),
            "realized_high": np.quantile(medians, 0.975),
            "state_space": np.median(state_space),
            "first_order": np.median(first_order),
            "share_closer_state_space_pct": 100 * closer.mean(),
            "share_above_first_order_pct": 100 * (realized > first_order).mean(),
        })
    return pd.DataFrame(rows)


def median_half_lives(block: pd.DataFrame) -> dict:
    """Median half lives in days under the two descriptions; a non-positive first
    autocorrelation counts as a half life of zero."""
    rho = (1.0 - block["kappa"]).to_numpy()
    first_order = np.zeros_like(rho)
    positive = rho > 0
    first_order[positive] = np.log(0.5) / np.log(rho[positive])
    persistent = np.log(0.5) / np.log(block["phi"].to_numpy())
    return {"first_order_days": float(np.median(first_order)),
            "persistent_days": float(np.median(persistent))}


def displacement_sums(x: np.ndarray, row: pd.Series, mode: str) -> np.ndarray:
    """(4, horizons) sums over the large displacements of one fund: realized,
    state space and first order numerators and the denominator.

    Deviations are in estimation block standard deviations. ``mode`` is one of
    ``DISPLACEMENT_MODES``:

    - "estimation mean": a date of the evaluation block is large when the absolute
      standardized deviation from the estimation block mean exceeds the
      estimation block quantile;
    - "evaluation mean": deviations are measured from the evaluation block mean,
      and large dates are re-selected on scores standardized by the evaluation
      block mean and standard deviation (same threshold);
    - "evaluation mean, same dates": the dates of the first mode, deviations from
      the evaluation block mean.

    Horizons reaching past the sample are dropped.
    """
    assert mode in DISPLACEMENT_MODES, mode
    split = config.ESTIMATION_DAYS
    mean, sd = np.nanmean(x[:split]), np.nanstd(x[:split], ddof=1)
    threshold = np.nanquantile(np.abs(x[:split] - mean) / sd, config.DISPLACEMENT_QUANTILE)
    center = mean if mode == "estimation mean" else np.nanmean(x[split:])
    if mode == "evaluation mean":
        score = np.abs(x - center) / np.nanstd(x[split:], ddof=1)
    else:
        score = np.abs(x - mean) / sd
    large = np.flatnonzero(score[split:] > threshold) + split
    deviation = (x - center) / sd
    fit = ss.Fit(row["phi"], row["a"], row["sigma2"], row["loglik"])
    persistent = ss.kalman_filter(x - center, fit).persistent / sd
    rho = 1.0 - row["kappa"]
    sums = np.zeros((4, len(config.DISPLACEMENT_HORIZONS)))
    for k, h in enumerate(config.DISPLACEMENT_HORIZONS):
        t = large[large + h < len(x)]
        t = t[np.isfinite(deviation[t + h])]
        sums[0, k] = np.sum(deviation[t] * deviation[t + h])
        sums[1, k] = ss.forecast(persistent[t], fit, h) @ deviation[t]
        sums[2, k] = rho ** h * np.sum(deviation[t] ** 2)
        sums[3, k] = np.sum(deviation[t] ** 2)
    return sums


def displacement_table(frame: pd.DataFrame, block: pd.DataFrame, reps: int,
                       rng: np.random.Generator) -> pd.DataFrame:
    """Remaining fraction of large displacements, pooled over the funds of ``block``,
    with 95% intervals from resampling funds.

    The intervals of the differences draw the funds independently for the realized
    and the expected term (matches Section 5.7); the ``_paired`` columns use the
    same funds for both terms.
    """
    independent = rng.spawn(1)[0]
    rows = []
    for mode in DISPLACEMENT_MODES:
        sums = np.stack([displacement_sums(frame[t].to_numpy(), block.loc[t], mode)
                         for t in block.index])
        draws = rng.integers(0, len(block), size=(reps, len(block)))
        total = sums.sum(axis=0)
        resampled = sums[draws].sum(axis=1)  # (reps, 4, horizons)
        point = total[:3] / total[3]
        boot = resampled[:, :3] / resampled[:, 3:4]
        others = independent.integers(0, len(block), size=(reps, len(block)))
        resampled_others = sums[others].sum(axis=1)
        expected = resampled_others[:, 1:3] / resampled_others[:, 3:4]
        for k, h in enumerate(config.DISPLACEMENT_HORIZONS):
            row = {"deviation_from": mode, "horizon": h, "funds": len(block)}
            columns = {"realized": boot[:, 0, k], "state_space": boot[:, 1, k],
                       "first_order": boot[:, 2, k],
                       "realized_minus_state_space": boot[:, 0, k] - expected[:, 0, k],
                       "realized_minus_first_order": boot[:, 0, k] - expected[:, 1, k]}
            values = {"realized": point[0, k], "state_space": point[1, k],
                      "first_order": point[2, k],
                      "realized_minus_state_space": point[0, k] - point[1, k],
                      "realized_minus_first_order": point[0, k] - point[2, k]}
            for name, sample in columns.items():
                row[name] = values[name]
                row[f"{name}_low"], row[f"{name}_high"] = np.quantile(sample, [0.025, 0.975])
            for name, j in (("state_space", 1), ("first_order", 2)):
                low, high = np.quantile(boot[:, 0, k] - boot[:, j, k], [0.025, 0.975])
                row[f"realized_minus_{name}_paired_low"] = low
                row[f"realized_minus_{name}_paired_high"] = high
            rows.append(row)
    return pd.DataFrame(rows)
