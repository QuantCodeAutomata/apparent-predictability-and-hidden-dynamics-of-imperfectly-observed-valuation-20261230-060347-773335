"""Economic identification of the components: creations and redemptions, NAV
asynchrony and fund characteristics (Sections 4.4, 5.3; Table 6)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, economics, funds, reporting


def creations(panel: data_loader.EtfPanel) -> pd.DataFrame:
    """Panel A: all funds, by group, and with 26 June treated as missing."""
    group = panel.info["group"]
    frame = funds.premium_frame(panel)
    full, _ = funds.run_tests(frame, group=group)
    members = full[full["in_set"]]
    persistent, transient = economics.components(frame, members)
    rows = []
    for horizon in config.CREATION_HORIZONS:
        data = economics.creation_panel(panel.shares, persistent, transient, horizon)
        rows.append({"sample": "All funds", "horizon": horizon,
                     **economics.creation_regression(data)})
        for name in config.GROUPS:
            tickers = members.index[members["group"] == name]
            subset = data[data["ticker"].isin(tickers)]
            rows.append({"sample": name, "horizon": horizon,
                         **economics.creation_regression(subset)})
    reduced = funds.premium_frame(panel, config.EXCLUDED_DATE)
    without, _ = funds.run_tests(reduced, group=group)
    # Same funds as the main set; the models are re-estimated without the date.
    same_funds = without.loc[members.index]
    persistent_w, transient_w = economics.components(reduced, same_funds)
    for horizon in config.CREATION_HORIZONS:
        data = economics.creation_panel(panel.shares, persistent_w, transient_w, horizon,
                                        config.EXCLUDED_DATE)
        rows.append({"sample": "All funds, without 26 June", "horizon": horizon,
                     **economics.creation_regression(data)})
    return pd.DataFrame(rows)


def asynchrony(persistent: pd.DataFrame, transient: pd.DataFrame,
               panel: data_loader.EtfPanel) -> pd.DataFrame:
    """Panel B: medians across funds by group."""
    per_fund = economics.market_regressions(
        persistent, transient, panel.nav[config.BENCHMARK_FUND])
    groups = panel.info.loc[per_fund.index, "group"]
    rows = []
    for name in config.GROUPS:
        sub = per_fund[groups == name]
        rows.append({"group": name, "funds": len(sub), **sub.median().to_dict()})
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame) -> None:
    """Responses of shares outstanding to the two components."""
    main = table[table["sample"] == "All funds"]
    figure, axis = plt.subplots(figsize=(6, 4))
    positions = np.arange(len(main))
    for offset, name in ((-0.2, "persistent"), (0.2, "transient")):
        axis.bar(positions + offset, main[name], width=0.4, label=f"{name} component",
                 yerr=1.96 * np.abs(main[name] / main[f"{name}_t"]), capsize=4)
    axis.set_xticks(positions, [f"{h} day(s)" for h in main["horizon"]])
    axis.set_ylabel("change of shares outstanding (%) per s.d.")
    axis.set_title("Creations and redemptions after a premium")
    axis.legend()
    reporting.save_figure(figure, "exp5_creations")


def main() -> None:
    panel = data_loader.load_etf_panel()
    table = creations(panel)
    reporting.save_table(table, "exp5_table6_panel_a")
    plot(table)
    frame = funds.premium_frame(panel)
    full, _ = funds.run_tests(frame, group=panel.info["group"])
    persistent, transient = economics.components(frame, full[full["in_set"]])
    reporting.save_table(asynchrony(persistent, transient, panel), "exp5_table6_panel_b")
    dispersion = []
    for name, component in (("transient", transient), ("persistent", persistent)):
        result = economics.dispersion_regression(component, panel.net_assets, panel.info)
        result.insert(0, "component", name)
        dispersion.append(result)
    reporting.save_table(pd.concat(dispersion, ignore_index=True), "exp5_table6_panel_c")
    reporting.log("exp5 done")


if __name__ == "__main__":
    main()
