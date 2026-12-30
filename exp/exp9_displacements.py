"""Persistence of large displacements and convergence risk (Sections 4.4, 5.7;
Table 8)."""

import matplotlib.pyplot as plt
import pandas as pd

from data import data_loader
from src import config, funds, persistence, reporting
from src.parallel import rng_for

_KEY = 90


def plot(table: pd.DataFrame) -> None:
    """Realized and expected remaining fractions by horizon."""
    main_rows = table[table["deviation_from"] == "estimation mean"]
    sets = list(main_rows["set"].unique())
    figure, axes = plt.subplots(1, len(sets), figsize=(4.5 * len(sets), 4), sharey=True,
                                squeeze=False)
    for axis, name in zip(axes[0], sets):
        sub = main_rows[main_rows["set"] == name]
        axis.errorbar(sub["horizon"], sub["realized"], fmt="o-", capsize=3, label="realized",
                      yerr=[sub["realized"] - sub["realized_low"],
                            sub["realized_high"] - sub["realized"]])
        axis.plot(sub["horizon"], sub["state_space"], "s--", label="state space")
        axis.plot(sub["horizon"], sub["first_order"], "^:", label="first order")
        diagnostic = table[(table["set"] == name)
                           & (table["deviation_from"] == "evaluation mean")]
        axis.plot(diagnostic["horizon"], diagnostic["realized"], "x-.",
                  label="realized, evaluation mean")
        axis.set_xlabel("horizon (trading days)")
        axis.set_title(name)
    axes[0][0].set_ylabel("fraction of a large displacement remaining")
    axes[0][0].legend()
    reporting.save_figure(figure, "exp9_displacements")


def main() -> None:
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    block, _ = funds.run_tests(frame.iloc[: config.ESTIMATION_DAYS],
                               group=panel.info["group"])
    ex_ante = block[block["in_set"]]
    sets = {"Ex ante set": ex_ante,
            "Fixed income": ex_ante[ex_ante["group"] == "Fixed income"],
            "US equity": ex_ante[ex_ante["group"] == "US equity"]}
    tables = []
    for name, members in sets.items():
        result = persistence.displacement_table(frame, members, config.DISPLACEMENT_BOOT,
                                                rng_for(_KEY))
        result.insert(0, "set", name)
        tables.append(result)
    table = pd.concat(tables, ignore_index=True)
    reporting.save_table(table, "exp9_table8_displacements")
    plot(table)
    reporting.log("exp9 done")


if __name__ == "__main__":
    main()
