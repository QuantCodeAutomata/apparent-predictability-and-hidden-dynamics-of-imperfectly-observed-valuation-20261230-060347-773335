"""Circulation in families of observed gaps: direct tests, null model checks, size,
power and one sided upper confidence bounds by test inversion (Sections 4.4, 5.2,
5.6; Table 4 and Section S9)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import circulation, config, families, funds, inference, reporting
from src.parallel import parallel_map

_BATCH = 50


def point_tables(fams: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 4 rows and null model diagnostics, one task per family."""
    tasks = [(f, i) for i, f in enumerate(fams)]
    table = pd.DataFrame(parallel_map(families.point_estimates, tasks))
    checks = pd.DataFrame(parallel_map(families.diagnostics, tasks))
    return table, checks


def size_table(fams: list) -> pd.DataFrame:
    """Rejection rates under the higher order reversible nulls."""
    keys = [(i, joint, start) for i in range(len(fams)) for joint in (False, True)
            for start in range(0, config.SIZE_SAMPLES, _BATCH)]
    tasks = [(fams[i], i, joint, start, min(_BATCH, config.SIZE_SAMPLES - start))
             for i, joint, start in keys]
    results = parallel_map(families.size_batch, tasks)
    rows = []
    for i, family in enumerate(fams):
        for joint in (False, True):
            p = np.concatenate([r for k, r in zip(keys, results) if k[:2] == (i, joint)])
            row = {"family": family.name, "innovations": "joint" if joint else "independent",
                   "samples": len(p)}
            for c, lag in enumerate(config.DIRECT_LAGS):
                row[f"size_h{lag}_pct"] = 100 * np.mean(p[:, c] <= config.TEST_LEVEL)
            rows.append(row)
    return pd.DataFrame(rows)


def power_table(fams: list) -> pd.DataFrame:
    """Power against couplings of known share, at the nominal level and with the
    critical p-value set to the 5% quantile of the design without coupling."""
    keys, tasks = [], []
    for i, family in enumerate(fams):
        fund = family.kind == "fund"
        shares = (0.0,) + (config.POWER_SHARES if fund else config.POWER_SHARES_FX)
        samples = config.POWER_SAMPLES if fund else config.POWER_SAMPLES_FX
        for share in shares:
            for orientation in range(config.ORIENTATIONS):
                keys.append((i, share))
                tasks.append((family, i, share, orientation, samples))
    results = parallel_map(families.power_batch, tasks)
    pooled = {}
    for key, p in zip(keys, results):
        pooled.setdefault(key, []).append(p)
    rows = []
    for (i, share), parts in pooled.items():
        p = np.concatenate(parts)
        null = np.concatenate(pooled[(i, 0.0)])
        row = {"family": fams[i].name, "population_share_pct": 100 * share,
               "samples": int(np.isfinite(p[:, 0]).sum())}
        for c, lag in enumerate(config.DIRECT_LAGS):
            valid = p[np.isfinite(p[:, c]), c]
            critical = np.quantile(null[:, c], config.TEST_LEVEL)
            row[f"power_h{lag}_pct"] = 100 * np.mean(valid <= config.TEST_LEVEL)
            row[f"adjusted_power_h{lag}_pct"] = 100 * np.mean(valid <= critical)
        rows.append(row)
    return pd.DataFrame(rows)


def inversion_table(fams: list, observed: np.ndarray) -> tuple[pd.DataFrame, list]:
    """Test inversion bound of every family; ``observed`` are the estimated shares."""
    grid = config.INVERSION_GRID
    keys = [(i, g) for i in range(len(fams)) for g in range(len(grid))]
    results = parallel_map(families.inversion_row, [(fams[i], i, g) for i, g in keys])
    rows, curves = [], []
    for i, family in enumerate(fams):
        quantiles = np.array([r for k, r in zip(keys, results) if k[0] == i])
        bound = circulation.inversion_bound(observed[i], grid, quantiles)
        rows.append({"family": family.name, "inversion_bound_pct": 100 * bound,
                     "grid_max_pct": 100 * grid[-1],
                     "inadmissible_cells": int(np.isnan(quantiles).sum())})
        curves.append(quantiles)
    return pd.DataFrame(rows), curves


def plot(table: pd.DataFrame) -> None:
    """Observed circulation share with both upper bounds."""
    figure, axis = plt.subplots(figsize=(7, 4))
    y = np.arange(len(table))
    axis.plot(table["share_pct"], y, "o", label="estimate")
    axis.plot(table["inversion_bound_pct"], y, "|", markersize=14,
              label="95% bound, test inversion")
    axis.plot(table["percentile_bound_pct"], y, "x",
              label="95th percentile, stationary bootstrap")
    axis.set_yticks(y, table["family"])
    axis.invert_yaxis()
    axis.set_xlabel("circulation share of linear predictable energy (%)")
    axis.set_title("Circulation in families of observed gaps")
    axis.legend(fontsize=8)
    reporting.save_figure(figure, "exp8_circulation_bounds")


def main() -> None:
    panel = data_loader.load_etf_panel()
    fx = data_loader.load_fx_closes()
    fams = families.build_families(funds.premium_frame(panel), panel.info["group"], fx.gaps)
    reporting.log("exp8: " + ", ".join(f"{f.name} {f.x.shape}" for f in fams))
    table, checks = point_tables(fams)
    reporting.save_table(checks, "exp8_null_diagnostics")
    reporting.log("exp8: point estimates done")
    bounds, _ = inversion_table(fams, table["share_pct"].to_numpy() / 100)
    table = table.merge(bounds, on="family")
    for column in ("p_higher_independent", "p_higher_joint"):
        reject = inference.benjamini_yekutieli(table[column].to_numpy())
        table[column.replace("p_", "by_")] = reject
    reporting.save_table(table, "exp8_table4_circulation")
    plot(table)
    reporting.save_table(size_table(fams), "exp8_size")
    reporting.save_table(power_table(fams), "exp8_power")
    reporting.log("exp8 done")


if __name__ == "__main__":
    main()
