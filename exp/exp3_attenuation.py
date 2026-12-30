"""Attenuation of circulation under imperfect observation in controlled vector systems
(Sections 4.3 and 5.2; Proposition 4, Table 3 and Section S5)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import attenuation, circulation, config, reporting
from src.parallel import parallel_map

CELL = ["dimension", "latent_share", "signal_share", "size"]


def tasks() -> list:
    """(dimension, latent share, signal share, T, draw) of every sample."""
    return [(d, share, signal, size, draw)
            for d in config.VAR_DIMENSIONS
            for share in config.CIRCULATION_SHARES
            for signal in config.SIGNAL_SHARES
            for size in config.VAR_SIZES
            for draw in range(config.VAR_REPS_LONG if size == max(config.VAR_SIZES)
                              else config.VAR_REPS)]


def summarize(samples: pd.DataFrame) -> pd.DataFrame:
    """One row per cell with population values of Proposition 4(c) and sample results."""
    rows = []
    for key, cell in samples.groupby(CELL, sort=False):
        d, share, signal, size = key
        fraction, population = circulation.population_observed(share, config.VAR_SPEED,
                                                               d, signal)
        admissible = cell[cell["moment_admissible"]]
        moment = d == config.MOMENT_DIMENSION
        rows.append({
            "dimension": d, "latent_share_pct": 100 * share, "signal_share": signal,
            "T": size, "samples": len(cell),
            "population_observed_share_pct": 100 * population,
            "median_observed_share_pct": 100 * cell["observed_share"].median(),
            "population_predictable_pct": 100 * fraction,
            "median_predictable_pct": 100 * cell["predictable_fraction"].median(),
            "wald_rejection_pct": 100 * cell["reject"].mean(),
            "moment_admissible_pct": (100 * cell["moment_admissible"].mean()
                                      if moment else np.nan),
            "moment_median_latent_share_pct": (100 * admissible["moment_share"].median()
                                               if moment and len(admissible) else np.nan),
        })
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame) -> None:
    """Population and estimated observed share, and test power, in dimension 5."""
    cell = table[(table["dimension"] == 5) & (table["latent_share_pct"] == 20)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    population = cell[cell["T"] == config.VAR_SIZES[0]]
    axes[0].plot(population["signal_share"], population["population_observed_share_pct"],
                 color="black", marker="s", label="population (Proposition 4(c))")
    for size, group in cell.groupby("T"):
        axes[0].plot(group["signal_share"], group["median_observed_share_pct"],
                     marker="o", label=f"median estimate, T = {size}")
        axes[1].plot(group["signal_share"], group["wald_rejection_pct"],
                     marker="o", label=f"T = {size}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("observed circulation share (%)")
    axes[0].set_title("Attenuation, d = 5, latent share 20%")
    axes[1].set_ylabel("rejection rate (%)")
    axes[1].set_title("Wald test of A = 0, 5% level")
    for axis in axes:
        axis.set_xlabel("signal share a")
        axis.legend(fontsize=8)
    reporting.save_figure(figure, "exp3_attenuation")


def main() -> None:
    work = tasks()
    reporting.log(f"exp3: {len(work)} samples")
    samples = pd.DataFrame(parallel_map(attenuation.attenuation_sample, work, chunksize=50))
    table = summarize(samples)
    reporting.save_table(table, "exp3_attenuation")
    plot(table)
    reporting.log("exp3 done")


if __name__ == "__main__":
    main()
