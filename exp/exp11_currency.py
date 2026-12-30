"""Currency triangular parity gaps: transient decomposition, linear benchmark out of
sample and positive control with added noise (Sections 4.1, 4.4, 5.6; Table S11)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, currency, families, funds, inference, reporting
from src.parallel import parallel_map


def table_s11(gaps: pd.DataFrame) -> pd.DataFrame:
    """One row per cross: decomposition, tests and out of sample comparisons."""
    series = [gaps[c].dropna().to_numpy() for c in gaps.columns]
    rows = parallel_map(currency.gap_analysis, [(y, i) for i, y in enumerate(series)])
    table = pd.DataFrame(rows)
    table.insert(0, "cross", gaps.columns)
    table["rejected"] = inference.benjamini_yekutieli(table["pvalue"].to_numpy())
    table["admissible"] = (table["phi"] > 0) & (table["phi"] < 1)
    table["clark_west_rejected"] = inference.benjamini_yekutieli(
        table["clark_west_p"].to_numpy())
    draws = currency.apparent_speed_draws(gaps.to_numpy(dtype=float), config.FX_APPARENT_BOOT)
    table["kappa_low"], table["kappa_high"] = np.quantile(draws, [0.025, 0.975], axis=0)
    median_low, median_high = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
    table.attrs["median_kappa_interval"] = (float(median_low), float(median_high))
    return table


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate statements of Section 5.6 and Section S6."""
    difference = table["realized_r2"] - table["predicted_half_kappa"]
    persistent = table[table["rejected"] & table["admissible"]]
    low, high = table.attrs["median_kappa_interval"]
    rows = {
        "crosses": len(table), "days_median": table["days"].median(),
        "median_abs_gap_bp": table["median_abs_bp"].median(),
        "kappa_min": table["kappa"].min(), "kappa_max": table["kappa"].max(),
        "kappa_median": table["kappa"].median(), "kappa_median_low": low,
        "kappa_median_high": high,
        "predicted_median_pct": 100 * table["predicted_half_kappa"].median(),
        "realized_median_pct": 100 * table["realized_r2"].median(),
        "difference_min": difference.min(), "difference_max": difference.max(),
        "lr_rejections_by": int(table["rejected"].sum()),
        "rejected_admissible": len(persistent),
        "min_transient_share_pct": 100 * persistent["transient_share"].min(),
        "median_transient_share_pct": 100 * persistent["transient_share"].median(),
        "phi_at_least_099": int((persistent["phi"] >= config.EDGE_PHI).sum()),
        "kpss_rejections": int((table["kpss_p"] < config.TEST_LEVEL).sum()),
        "state_space_gain_median_pct": table["state_space_gain_pct"].median(),
        "state_space_gain_max_pct": table["state_space_gain_pct"].max(),
        "clark_west_rejections_by": int(table["clark_west_rejected"].sum()),
    }
    return pd.DataFrame([rows])


def control(gaps: pd.DataFrame, premiums: pd.DataFrame) -> pd.DataFrame:
    """Median share of the added noise variance attributed to the transient part."""
    sets = {"Currency gaps": gaps, "Funds of the full sample set": premiums}
    rows = []
    for name, frame in sets.items():
        for ratio in config.POSITIVE_CONTROL_RATIOS:
            results = pd.DataFrame(parallel_map(
                currency.positive_control,
                [(frame[c].to_numpy(dtype=float), i, ratio) for i, c in enumerate(frame.columns)]))
            rows.append({"set": name, "noise_to_series_variance": ratio,
                         "series": len(results), "draws": config.POSITIVE_CONTROL_DRAWS,
                         "attributed_median": results["attributed"].median(),
                         "attributed_q25": results["attributed"].quantile(0.25),
                         "attributed_q75": results["attributed"].quantile(0.75),
                         "median_abs_phi_change": results["phi_change"].median()})
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame) -> None:
    """Predicted kappa/2 against the realized fraction of the frozen forecast."""
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(100 * table["predicted_half_kappa"], 100 * table["realized_r2"], s=18)
    for row in table.itertuples():
        axis.annotate(row.cross, (100 * row.predicted_half_kappa, 100 * row.realized_r2),
                      fontsize=6)
    low = 100 * min(table["predicted_half_kappa"].min(), table["realized_r2"].min()) - 1
    high = 100 * max(table["predicted_half_kappa"].max(), table["realized_r2"].max()) + 1
    axis.plot([low, high], [low, high], color="black", linewidth=0.8, label="45 degree line")
    axis.set_xlabel("predicted kappa/2, first block (%)")
    axis.set_ylabel("realized out of sample R^2, second block (%)")
    axis.set_title("Currency parity gaps: linear benchmark")
    axis.legend()
    reporting.save_figure(figure, "exp11_currency_benchmark")


def main() -> None:
    fx = data_loader.load_fx_closes()
    gaps = fx.gaps
    reporting.log(f"exp11: {gaps.shape[1]} gaps, {len(gaps)} days "
                  f"{gaps.index[0].date()} to {gaps.index[-1].date()}; sources {fx.sources}")
    table = table_s11(gaps)
    reporting.save_table(table, "exp11_tableS11_currency")
    # The limited series (gaps clipped around their medians, Section 4.4) separate
    # the effect of isolated outlying quotes from the rest of the series.
    limited = pd.DataFrame(families.clip_robust(gaps.to_numpy(dtype=float)),
                           index=gaps.index, columns=gaps.columns)
    # Sensitivity to the data provider: the days served by the Massive history only.
    massive = gaps.loc[config.FX_MASSIVE_START:]
    summaries = pd.concat([summary(table), summary(table_s11(limited)),
                           summary(table_s11(massive))])
    summaries.insert(0, "series", ["as recorded", "limited", "Massive history only"])
    reporting.save_table(summaries, "exp11_summary")
    plot(table)
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    full, _ = funds.run_tests(frame, group=panel.info["group"])
    premiums = frame.loc[:, full["in_set"].to_numpy()]
    reporting.save_table(control(gaps, premiums), "exp11_positive_control")
    reporting.log("exp11 done")


if __name__ == "__main__":
    main()
