"""Recovery of persistent and transient components in controlled univariate systems
(Sections 4.3 and 5.1; Table 1 and Table S8)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, recovery, reporting
from src.parallel import parallel_map


def summarize(samples: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """One row per process and sample size with the statistics of Table 1."""
    rows = []
    for (design, size), cell in samples.groupby(["design", "size"], sort=False):
        share, speed = recovery.POPULATION[design]
        selected = cell.loc[cell["reject"], "speed"]
        informative = share > 0 and len(selected) > 0
        covered = coverage.loc[coverage["design"] == design, "covered"]
        rows.append({
            "process": design, "T": size, "replications": len(cell),
            "population_transient_pct": 100 * share, "population_speed": speed,
            "rejection_pct": 100 * cell["reject"].mean(),
            "median_transient_pct": 100 * cell["transient_share"].median(),
            "median_speed": selected.median() if informative else np.nan,
            "rmse_speed": (np.sqrt(np.mean((selected - speed) ** 2))
                           if informative else np.nan),
            "coverage_pct": (100 * covered.mean()
                             if size == config.COVERAGE_SIZE and len(covered) else np.nan),
        })
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame) -> None:
    """Rejection rate and median latent speed against the sample size."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for design, group in table.groupby("process", sort=False):
        axes[0].plot(group["T"], group["rejection_pct"], marker="o", label=design)
        axes[1].plot(group["T"], group["median_speed"], marker="o", label=design)
    axes[0].set_ylabel("rejection rate (%)")
    axes[1].set_ylabel("median latent speed where the test rejects")
    axes[0].set_title("Test of no transient component, 5% level")
    axes[1].set_title("Estimated latent speed 1 - phi")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("sample size T")
        axis.legend(fontsize=8)
    reporting.save_figure(figure, "exp1_recovery")


def main() -> None:
    tasks = []
    for design in recovery.DESIGNS:
        for size in config.RECOVERY_SIZES:
            reps = (config.RECOVERY_REPS_LONG if size == max(config.RECOVERY_SIZES)
                    else config.RECOVERY_REPS)
            tasks += [(design, size, draw) for draw in range(reps)]
    reporting.log(f"exp1: {len(tasks)} test samples")
    samples = pd.DataFrame(parallel_map(recovery.recovery_sample, tasks, chunksize=4))
    reporting.log("exp1: coverage samples")
    coverage = pd.DataFrame(parallel_map(
        recovery.coverage_sample,
        [(design, draw) for design in config.COVERAGE_DESIGNS
         for draw in range(config.COVERAGE_SAMPLES)], chunksize=2))
    table = summarize(samples, coverage)
    reporting.save_table(table, "exp1_recovery")
    plot(table)
    reporting.log("exp1 done")


if __name__ == "__main__":
    main()
