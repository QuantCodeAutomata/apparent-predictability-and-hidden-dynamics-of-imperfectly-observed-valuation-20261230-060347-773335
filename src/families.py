"""Families of observed gaps and the circulation analysis of one family
(Sections 4.4, 5.2, 5.6, S4, S9; Table 4).

A family is a complete (days, d) array; ``kind`` is "fund" or "fx" and selects the
replication counts and coupling shares of Table S18.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from src import circulation as circ
from src import config
from src.parallel import rng_for

_KEY = 80
PC_GROUPS = ("US equity", "International equity", "Fixed income",
             "Alternative and multi-asset")


class Family(NamedTuple):
    """One family of gaps analysed jointly."""

    name: str
    kind: str
    x: np.ndarray


def clip_robust(x: np.ndarray, width: float = config.CLIP_ROBUST_SD) -> np.ndarray:
    """Clip each column at ``width`` robust standard deviations (1.4826 MAD) around
    its median."""
    median = np.nanmedian(x, axis=0)
    scale = 1.4826 * np.nanmedian(np.abs(x - median), axis=0)
    return np.clip(x, median - width * scale, median + width * scale)


def build_families(frame: pd.DataFrame, groups: pd.Series, fx_gaps: pd.DataFrame) -> list:
    """The Select Sector, principal component and currency families of Table 4.

    ``frame`` is the (days, funds) log premium panel, ``fx_gaps`` the currency gaps;
    days with any missing currency gap are dropped from the currency family.
    """
    families = [Family("Select Sector funds", "fund",
                       frame[list(config.SELECT_SECTOR)].to_numpy(dtype=float))]
    for group in PC_GROUPS:
        members = groups.index[groups == group]
        components = circ.principal_components(
            frame[members].to_numpy(dtype=float), config.ESTIMATION_DAYS)
        families.append(Family(f"{group} components", "fund", components))
    gaps = fx_gaps.dropna().to_numpy(dtype=float)
    families.append(Family("Currency gaps", "fx", gaps))
    families.append(Family("Currency gaps, limited", "fx", clip_robust(gaps)))
    for family in families:
        assert np.isfinite(family.x).all(), f"{family.name}: missing values"
    return families


def point_estimates(family: Family, index: int) -> dict:
    """Eq. (6) terms, direct tests, null model tests, percentile bound and moment
    estimator of one family."""
    x = family.x
    rng = rng_for(_KEY, 1, index)
    terms = circ.sample_decomposition(x)
    null_reps = config.NULL_BOOT if family.kind == "fund" else config.NULL_BOOT_FX
    moment = circ.moment_estimator(x)
    admissible, median_latent = circ.moment_bootstrap(x, config.MOMENT_BOOT, rng)
    out = {
        "family": family.name, "dimension": x.shape[1], "days": x.shape[0],
        "half_mean_speed_pct": 100 * terms.half_mean_speed,
        "dispersion_pct": 100 * terms.dispersion,
        "circulation_pct": 100 * terms.circulation,
        "share_pct": 100 * terms.share,
        "percentile_bound_pct": 100 * circ.percentile_bound(x, config.PERCENTILE_BOOT, rng),
    }
    for lag in config.DIRECT_LAGS:
        out[f"p_block_h{lag}"] = circ.norm_test(x, lag, config.DIRECT_BOOT, rng)
        out[f"p_wald_h{lag}"] = (circ.wald_test(x, lag)
                                 if x.shape[1] <= 5 else float("nan"))
    out["p_first_order"] = circ.first_order_test(x, null_reps, rng)
    out["p_higher_independent"] = circ.higher_order_test(x, null_reps, False, rng)
    out["p_higher_joint"] = circ.higher_order_test(x, null_reps, True, rng)
    out.update({
        "moment_admissible_point": bool(moment.admissible),
        "moment_share_point_pct": 100 * moment.share if moment.admissible else float("nan"),
        "moment_admissible_boot_pct": 100 * admissible,
        "moment_median_share_pct": 100 * median_latent,
    })
    return out


def diagnostics(family: Family, index: int, reps: int = 200) -> dict:
    """Stability and covariance fit of the first order null of one family."""
    return {"family": family.name,
            **circ.null_diagnostics(family.x, reps, rng_for(_KEY, 2, index))}


def _direct_pvalues(path: np.ndarray, rng: np.random.Generator) -> list:
    return [circ.norm_test(path, lag, config.SIZE_BOOT, rng) for lag in config.DIRECT_LAGS]


def size_batch(family: Family, index: int, joint: bool, start: int, count: int) -> np.ndarray:
    """(count, lags) p-values of the direct test under the higher order reversible
    null fitted to the family."""
    model = circ.higher_order_model(family.x)
    out = []
    for draw in range(start, start + count):
        rng = rng_for(_KEY, 3, index, int(joint), draw)
        path = circ.simulate_higher_order(model, family.x.shape[0], joint, rng)
        out.append(_direct_pvalues(path, rng))
    return np.array(out)


def power_batch(family: Family, index: int, share: float, orientation: int,
                samples: int) -> np.ndarray:
    """(samples, lags) p-values of the direct test under the first order model with
    an antisymmetric coupling of population share ``share``."""
    orientations = circ.random_couplings(family.x.shape[1], config.ORIENTATIONS,
                                         rng_for(_KEY, 4, index))
    coupling = (circ.scaled_coupling(family.x, orientations[orientation], share)
                if share > 0 else None)
    model = circ.first_order_model(family.x, coupling=coupling, rescale=True)
    if np.abs(np.linalg.eigvals(model.phi)).max() >= 1.0:
        return np.full((samples, len(config.DIRECT_LAGS)), np.nan)
    rng = rng_for(_KEY, 5, index, orientation, round(1e5 * share))
    return np.array([_direct_pvalues(
        circ.simulate_first_order(model, family.x.shape[0], rng), rng)
        for _ in range(samples)])


def inversion_row(family: Family, index: int, grid_index: int) -> list:
    """5% quantiles of the estimated share at one population share of the grid."""
    orientations = circ.random_couplings(family.x.shape[1], config.ORIENTATIONS,
                                         rng_for(_KEY, 4, index))
    return circ.inversion_quantiles(family.x, float(config.INVERSION_GRID[grid_index]),
                                    orientations, config.INVERSION_SAMPLES,
                                    rng_for(_KEY, 6, index, grid_index))
