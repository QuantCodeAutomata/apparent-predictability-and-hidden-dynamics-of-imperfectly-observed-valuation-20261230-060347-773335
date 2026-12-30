"""Size and power calibration of the test for a transient component
(Sections 4.3 and 5.1; Table 2 and Table S9)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from data.generate_synthetic import simulate_panel
from src import config, inference, recovery, reporting
from src.parallel import parallel_map, rng_for


def sample_count(design: str, size: int, method: str) -> int:
    """Number of simulated series of a cell (Section 4.3 and Table 2)."""
    if size < max(config.CALIBRATION_SIZES):
        return config.CALIBRATION_REPS
    null = design not in config.ALTERNATIVES
    if method == "wild":
        return config.WILD_REPS_LONG_NULL if null else config.WILD_REPS_LONG_ALT
    return config.CALIBRATION_REPS_LONG_NULL if null else config.CALIBRATION_REPS_LONG_ALT


def calibration_tasks() -> list:
    """(design, size, draw, method) of every test."""
    designs = [label for label, _, _ in recovery.null_labels()] + list(config.ALTERNATIVES)
    return [(design, size, draw, method)
            for size in config.CALIBRATION_SIZES
            for method in ("resample", "wild")
            for design in designs
            for draw in range(sample_count(design, size, method))]


def summarize(samples: pd.DataFrame) -> pd.DataFrame:
    """Rejection rate with Wilson interval, edge frequencies and selected speed."""
    rows = []
    for (design, size, method), cell in samples.groupby(["design", "size", "method"],
                                                        sort=False):
        low, high = proportion_confint(cell["reject"].sum(), len(cell), method="wilson")
        chosen = cell[cell["reject"] & (cell["phi"] > 0) & (cell["phi"] < 1)]
        rows.append({
            "design": design, "T": size, "method": method, "samples": len(cell),
            "rejection_pct": 100 * cell["reject"].mean(),
            "wilson_low_pct": 100 * low, "wilson_high_pct": 100 * high,
            "phi_ge_0.99_pct": 100 * (cell["phi"] >= config.EDGE_PHI).mean(),
            "phi_le_0_pct": 100 * (cell["phi"] <= 0).mean(),
            "a_le_0.011_pct": 100 * (cell["a"] <= config.EDGE_A).mean(),
            "median_selected_speed": (1.0 - chosen["phi"]).median() if len(chosen) else np.nan,
        })
    return pd.DataFrame(rows)


def panel_study(common_weight: float) -> pd.DataFrame:
    """False discovery proportions of Benjamini-Yekutieli in panels with common shocks."""
    rows = []
    for design_key, alternatives in enumerate((0, config.PANEL_ALTERNATIVES)):
        for panel in range(config.PANEL_COUNT):
            identifier = 100 * design_key + panel
            data = simulate_panel(alternatives, rng_for(7, design_key, panel), common_weight)
            out = parallel_map(
                recovery.panel_series_test,
                [(data[:, j], identifier, j) for j in range(config.PANEL_SERIES)],
                chunksize=3)
            pvalues = np.array([p for p, _ in out])
            phis = np.array([phi for _, phi in out])
            family = inference.benjamini_yekutieli(pvalues)
            subset = family & (phis > 0) & (phis < 1)
            null = np.arange(config.PANEL_SERIES) >= alternatives
            rows.append({
                "series_with_component": alternatives,
                "rejections_family": family.sum(), "rejections_subset": subset.sum(),
                "fdp_family_pct": 100 * (family & null).sum() / max(family.sum(), 1),
                "fdp_subset_pct": 100 * (subset & null).sum() / max(subset.sum(), 1),
                "nominal_5pct_rejections": int((pvalues <= config.TEST_LEVEL).sum()),
            })
            reporting.log(f"panel {design_key}-{panel}: {rows[-1]}")
    table = pd.DataFrame(rows).groupby("series_with_component", as_index=False).mean()
    table.insert(1, "panels", config.PANEL_COUNT)
    return table


def plot(table: pd.DataFrame) -> None:
    """Rejection rates of both bootstrap schemes at T = 483."""
    cell = table[table["T"] == 483]
    wide = cell.pivot(index="design", columns="method", values="rejection_pct")
    wide = wide.loc[cell["design"].unique()]
    figure, axis = plt.subplots(figsize=(9, 6))
    wide.plot.barh(ax=axis)
    axis.axvline(100 * config.TEST_LEVEL, color="black", linestyle="--", label="5% level")
    axis.invert_yaxis()
    axis.set_xlabel("rejection rate (%) at T = 483")
    axis.set_ylabel("")
    axis.set_title("Test for a transient component: size and power")
    axis.legend()
    reporting.save_figure(figure, "exp2_rejection_rates")


def main() -> None:
    tasks = calibration_tasks()
    reporting.log(f"exp2: {len(tasks)} test samples")
    samples = []
    for size in config.CALIBRATION_SIZES:
        chunk = [task for task in tasks if task[1] == size]
        samples += parallel_map(recovery.calibration_sample, chunk, chunksize=5)
        reporting.save_table(summarize(pd.DataFrame(samples)), "exp2_size_power")
    plot(summarize(pd.DataFrame(samples)))
    reporting.log("exp2: panels")
    reporting.save_table(panel_study(config.PANEL_COMMON_WEIGHT), "exp2_panel_fdr")
    reporting.save_table(panel_study(config.PANEL_COMMON_WEIGHT_SENSITIVITY),
                         "exp2_panel_fdr_sensitivity")
    reporting.log("exp2 done")


if __name__ == "__main__":
    main()
