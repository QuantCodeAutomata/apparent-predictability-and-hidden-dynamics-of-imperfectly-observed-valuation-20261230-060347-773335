"""Identification across horizons: out of sample horizon profile of the premium
autocorrelations (Sections 4.4, 5.4; Figure 4)."""

import matplotlib.pyplot as plt
import pandas as pd

from data import data_loader
from src import config, funds, persistence, reporting
from src.parallel import rng_for

_KEY = 60


def plot(table: pd.DataFrame) -> None:
    """Realized and predicted median autocorrelations by horizon."""
    sets = list(table["set"].unique())
    figure, axes = plt.subplots(1, len(sets), figsize=(5.5 * len(sets), 4), squeeze=False)
    for axis, name in zip(axes[0], sets):
        sub = table[table["set"] == name]
        axis.errorbar(sub["horizon"], sub["realized"], fmt="o", capsize=3, label="realized",
                      yerr=[sub["realized"] - sub["realized_low"],
                            sub["realized_high"] - sub["realized"]])
        axis.plot(sub["horizon"], sub["state_space"], "s-", label="state space: a phi^h")
        axis.plot(sub["horizon"], sub["first_order"], "^--", label="first order: rho_1^h")
        axis.set_xscale("log")
        axis.set_xticks(config.HORIZONS, [str(h) for h in config.HORIZONS])
        axis.set_xlabel("horizon (trading days)")
        axis.set_ylabel("median autocorrelation, evaluation block")
        axis.set_title(name)
        axis.legend()
    reporting.save_figure(figure, "exp6_horizon_profile")


def main() -> None:
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    block, _ = funds.run_tests(frame.iloc[: config.ESTIMATION_DAYS],
                               group=panel.info["group"])
    ex_ante = block[block["in_set"]]
    sets = {"Ex ante set": ex_ante,
            "Fixed income": ex_ante[ex_ante["group"] == "Fixed income"]}
    tables, half_lives = [], []
    for name, members in sets.items():
        profile = persistence.horizon_profile(frame, members, config.HORIZON_BOOT,
                                              rng_for(_KEY))
        profile.insert(0, "set", name)
        tables.append(profile)
        half_lives.append({"set": name, "funds": len(members),
                           **persistence.median_half_lives(members)})
    table = pd.concat(tables, ignore_index=True)
    reporting.save_table(table, "exp6_horizon_profile")
    reporting.save_table(pd.DataFrame(half_lives), "exp6_half_lives")
    plot(table)
    reporting.log("exp6 done")


if __name__ == "__main__":
    main()
