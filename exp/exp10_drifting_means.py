"""Drifting or shifting means as alternatives to slow correction (Sections 4.4, 5.3,
S7; Table S12 and Figure S3)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, drift, funds, reporting
from src.parallel import parallel_map


def _summary(name: str, rows: pd.DataFrame) -> dict:
    """One set of Panels A and B of Table S12."""
    out = {
        "set": name, "funds": len(rows),
        "lr_rejections": int((rows["p_value"] <= config.TEST_LEVEL).sum()),
        "zero_drift": int(rows["zero_drift"].sum()),
        "negative_phi": int(rows["negative_phi"].sum()),
    }
    out.update({f"bic_{m}": int((rows["preferred"] == m).sum()) for m in ("M0", "M1", "M2")})
    out.update({f"speed_{m}": rows[f"speed_{m}"].median() for m in ("M0", "M1", "M2")})
    out.update({f"half_life_{m}": rows[f"half_life_{m}"].median() for m in ("M0", "M1")})
    out.update({f"transient_{m}_pct": 100 * rows[f"transient_{m}"].median()
                for m in ("M0", "M1", "M2")})
    return out


def plot(profile: pd.DataFrame) -> None:
    """Summed likelihood profiles of the full sample set."""
    figure, axis = plt.subplots(figsize=(7, 4))
    for model, label in (("M0", "constant mean (M0)"), ("M1", "random walk mean (M1)")):
        axis.plot(profile["latent_speed"], profile[f"{model}_summed"], label=label)
    axis.set_xscale("log")
    axis.set_ylim(max(profile["M0_summed"].min(), -600), 10)
    axis.set_xlabel("latent speed 1 - phi (per day)")
    axis.set_ylabel("summed log likelihood relative to each fund's maximum")
    axis.set_title("Likelihood profile over the latent coefficient, full sample set")
    axis.legend()
    reporting.save_figure(figure, "exp10_likelihood_profile")


def main() -> None:
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    full, block = funds.selections(panel)
    names = list(frame.columns)
    series = [frame[name].to_numpy(dtype=float) for name in names]
    compared = pd.DataFrame(parallel_map(drift.compare_models, [(y,) for y in series]),
                            index=names)
    reporting.log("exp10 models estimated")
    sets = {
        "All funds": np.ones(len(names), dtype=bool),
        "Full sample set": full.loc[names, "in_set"].to_numpy(dtype=bool),
        "Ex ante set": block.loc[names, "in_set"].to_numpy(dtype=bool),
    }
    reporting.save_table(pd.DataFrame([_summary(n, compared[m]) for n, m in sets.items()]),
                         "exp10_models")

    reporting.save_table(pd.DataFrame([
        {"set": name, "M2_extra_parameters": k,
         **{f"bic_{m}": int((compared.loc[mask, f"preferred_extra{k}"] == m).sum())
            for m in ("M0", "M1", "M2")}}
        for name, mask in sets.items() for k in config.BREAK_BIC_EXTRA_SENSITIVITY
    ]), "exp10_bic_sensitivity")

    split, horizons = config.ESTIMATION_DAYS, config.FORECAST_HORIZONS
    scores = parallel_map(drift.frozen_forecast_r2, [(y, split, horizons) for y in series])
    r2 = {m: np.array([s[m] for s in scores]) for m in ("M0", "M1")}
    rows = [{
        "set": name, "horizon": h, "funds": int(mask.sum()),
        "r2_M0_pct": 100 * np.median(r2["M0"][mask, k]),
        "r2_M1_pct": 100 * np.median(r2["M1"][mask, k]),
        "M1_better_pct": 100 * np.mean(r2["M1"][mask, k] > r2["M0"][mask, k]),
    } for name, mask in sets.items() for k, h in enumerate(horizons)]
    reporting.save_table(pd.DataFrame(rows), "exp10_forecasts")

    members = [y for y, keep in zip(series, sets["Full sample set"]) if keep]
    speeds = config.PROFILE_SPEEDS
    speeds = np.unique(speeds)
    profiles = np.array(parallel_map(drift.likelihood_profile, [(y, speeds) for y in members]))
    summed = profiles.sum(axis=0)
    mean_m1 = profiles.mean(axis=0)[1]
    table = pd.DataFrame({"latent_speed": speeds, "M0_summed": summed[0],
                          "M1_summed": summed[1], "M1_mean_per_fund": mean_m1})
    reporting.save_table(table, "exp10_likelihood_profile")
    plot(table)
    reporting.log("exp10 done")


if __name__ == "__main__":
    main()
