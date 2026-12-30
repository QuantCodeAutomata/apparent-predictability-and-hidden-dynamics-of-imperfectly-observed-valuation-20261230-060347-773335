"""Frozen out of sample forecasts against competitive benchmarks and the linear
benchmark of Proposition 1 (Sections 4.4, 5.5, S2; Table 7 and Table S2)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, forecasting, funds, inference, reporting, resampling
from src.parallel import parallel_map, rng_for

_KEY = 70


def comparison(errors: list, members: np.ndarray, label: str) -> list:
    """Panels A and B: medians across the funds of one set, by model and horizon."""
    rows = []
    for model in forecasting.MODELS:
        scores = [forecasting.fund_scores(errors[j], model) for j in members]
        base = [forecasting.fund_scores(errors[j], "no_change") for j in members]
        for k, h in enumerate(config.FORECAST_HORIZONS):
            rows.append({
                "set": label, "funds": len(members), "model": model, "horizon": h,
                "r2_pct": 100 * np.median([s["r2"][k] for s in scores]),
                "log_score_gain_nats": np.median(
                    [s["log_score"][k] - b["log_score"][k] for s, b in zip(scores, base)]),
                "mae_reduction_pct": 100 * np.median(
                    [1 - s["mae"][k] / b["mae"][k] for s, b in zip(scores, base)]),
            })
    return rows


def _stack(errors: list, members: np.ndarray, model: str, k: int) -> np.ndarray:
    return np.stack([errors[j][model]["errors"][k] for j in members])


def differences(errors: list, members: np.ndarray, rivals: tuple, reference: str,
                label: str) -> list:
    """Panel C: loss of each rival minus that of ``reference``."""
    rows = []
    for rival in rivals:
        for k, h in enumerate(config.FORECAST_HORIZONS):
            row = forecasting.loss_differences(
                _stack(errors, members, rival, k), _stack(errors, members, reference, k),
                _stack(errors, members, "no_change", k), config.FORECAST_BOOT,
                rng_for(_KEY, 1, k))
            rows.append({"set": label, "rival": rival, "reference": reference,
                         "horizon": h, "funds": len(members), **row})
    return rows


def seed_sensitivity(errors: list, members: np.ndarray, rival: str) -> pd.DataFrame:
    """Range of the loss interval endpoints of ``rival`` across bootstrap seeds."""
    rows = []
    for k, h in enumerate(config.FORECAST_HORIZONS):
        draws = pd.DataFrame([forecasting.loss_differences(
            _stack(errors, members, rival, k), _stack(errors, members, "state_space", k),
            _stack(errors, members, "no_change", k), config.FORECAST_BOOT,
            rng_for(_KEY, 3, seed, k)) for seed in range(config.FORECAST_SEED_CHECKS)])
        rows.append({"set": "Ex ante set", "rival": rival, "horizon": h,
                     "seeds": len(draws),
                     "low_pct_min": draws["low_pct"].min(),
                     "low_pct_max": draws["low_pct"].max(),
                     "high_pct_min": draws["high_pct"].min(),
                     "high_pct_max": draws["high_pct"].max(),
                     "seeds_excluding_zero": int((draws["low_pct"] > 0).sum())})
    return pd.DataFrame(rows)


def clark_west_table(errors: list, members: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """One step Clark-West tests of the state space forecast against the linear and
    second order forecasts, with Benjamini-Yekutieli control within the set."""
    rows = []
    for small in forecasting.BENCHMARKS:
        p_values = []
        for j in members:
            origins = np.isfinite(errors[j]["target"][0])
            _, p = resampling.clark_west(
                errors[j]["target"][0][origins], errors[j][small]["forecast"][0][origins],
                errors[j]["state_space"]["forecast"][0][origins])
            p_values.append(p)
        p_values = np.array(p_values)
        rejected = inference.benjamini_yekutieli(p_values)
        gain = np.array([
            (np.nansum(errors[j][small]["errors"][0] ** 2)
             - np.nansum(errors[j]["state_space"]["errors"][0] ** 2))
            / np.nansum(errors[j]["no_change"]["errors"][0] ** 2) for j in members])
        for group in ["All"] + sorted(set(groups[members])):
            keep = np.ones(len(members), bool) if group == "All" else groups[members] == group
            rows.append({
                "benchmark": small, "group": group, "funds": int(keep.sum()),
                "median_gain_pct": 100 * np.median(gain[keep]),
                "positive_pct": 100 * np.mean(gain[keep] > 0),
                "p_below_0.05_pct": 100 * np.mean(p_values[keep] < config.TEST_LEVEL),
                "by_rejections": int(rejected[keep].sum()),
            })
    return pd.DataFrame(rows)


def linear_table(frame: pd.DataFrame, block: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Table S2 over its four universes; also the all-funds values for the figure."""
    values = frame.to_numpy()
    groups = block["group"].to_numpy()
    stamp = frame.index.get_loc(pd.Timestamp(config.EXCLUDED_DATE))
    transitions = np.arange(config.ESTIMATION_DAYS, len(frame) - 1)
    keep = (transitions != stamp) & (transitions + 1 != stamp)
    universes = {"All funds": np.ones(len(block), bool),
                 "Compatible with stationarity": block["compatible"].to_numpy()}
    rows, figure_data = [], None
    for suffix, selection in (("", None), (", without 26 June", keep)):
        bench = forecasting.linear_benchmark(values, config.PREDICTED_LINEAR_BOOT,
                                             rng_for(_KEY, 2), selection)
        figure_data = figure_data or bench
        for name, mask in universes.items():
            rows.append({"universe": name + suffix,
                         **forecasting.benchmark_row(bench, groups, mask)})
    return pd.DataFrame(rows), figure_data


def plot(bench: dict, groups: np.ndarray) -> None:
    """Predicted kappa/2 against the realized fraction, fund by fund."""
    figure, axis = plt.subplots(figsize=(5.5, 5))
    for group in sorted(set(groups)):
        member = groups == group
        axis.scatter(bench["predicted"][member], bench["realized"][member], s=12, label=group)
    low, high = 0.0, max(bench["predicted"].max(), bench["realized"].max())
    axis.plot([low, high], [low, high], color="black", linewidth=0.8)
    axis.set_xlabel("predicted fraction kappa/2 (estimation block)")
    axis.set_ylabel("realized out of sample R^2 (evaluation block)")
    axis.set_title("Frozen linear forecast")
    axis.legend(fontsize=8)
    reporting.save_figure(figure, "exp7_linear_benchmark")


def main() -> None:
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    block, _ = funds.run_tests(frame.iloc[: config.ESTIMATION_DAYS],
                               group=panel.info["group"])
    block = block.loc[frame.columns]
    errors = parallel_map(forecasting.fund_errors,
                          [(frame[t].to_numpy(),) for t in frame.columns], chunksize=4)
    reporting.log("exp7: forecasts done")
    groups = block["group"].to_numpy()
    ex_ante = np.flatnonzero(block["in_set"].to_numpy())
    everyone = np.arange(len(block))
    scores = pd.DataFrame(comparison(errors, ex_ante, "Ex ante set")
                          + comparison(errors, everyone, "All funds"))
    reporting.save_table(scores, "exp7_table7_scores")
    rivals = tuple(m for m in forecasting.MODELS if m not in ("state_space", "no_change"))
    losses = pd.DataFrame(
        differences(errors, ex_ante, rivals, "state_space", "Ex ante set")
        + differences(errors, ex_ante, forecasting.BENCHMARKS, "state_space", "Ex ante set")
        + differences(errors, np.flatnonzero(~block["in_set"].to_numpy()), ("linear",),
                      "state_space", "Outside the ex ante set"))
    for group in sorted(set(groups[ex_ante])):
        members = ex_ante[groups[ex_ante] == group]
        losses = pd.concat([losses, pd.DataFrame(differences(
            errors, members, ("linear",), "state_space", f"Ex ante, {group}"))])
    reporting.save_table(losses, "exp7_table7_loss_differences")
    reporting.save_table(seed_sensitivity(errors, ex_ante, "local_level"),
                         "exp7_interval_seed_sensitivity")
    reporting.save_table(clark_west_table(errors, ex_ante, groups), "exp7_clark_west")
    table_s2, bench = linear_table(frame, block)
    reporting.save_table(table_s2, "exp7_tableS2_linear_benchmark")
    plot(bench, groups)
    reporting.log("exp7 done")


if __name__ == "__main__":
    main()
