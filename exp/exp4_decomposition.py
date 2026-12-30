"""Persistent and transient decomposition of daily ETF premiums to net asset value
(Sections 4.2, 5.3; Table 5, Figures 2 and 3, Tables S4 and S5)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, funds, inference, reporting, specifications, uncertainty
from src.parallel import parallel_map, rng_for


def panel_a(full: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
    """Table 5, Panel A: all funds by group."""
    rows = []
    for name in (*config.GROUPS, "All funds"):
        f = full if name == "All funds" else full[full["group"] == name]
        b = block.loc[f.index]
        rows.append({
            "group": name, "funds": len(f), "median_sd_bp": f["sd"].median(),
            "kappa_median": f["kappa"].median(), "kappa_q25": f["kappa"].quantile(0.25),
            "kappa_q75": f["kappa"].quantile(0.75),
            "kappa_min": f["kappa"].min(), "kappa_max": f["kappa"].max(),
            "compatible_full": int(f["compatible"].sum()),
            "compatible_estimation": int(b["compatible"].sum()),
            "kpss_rejects_full": int((f["kpss_p"] < config.TEST_LEVEL).sum()),
            "rejections_full": int(f["rejected"].sum()), "set_full": int(f["in_set"].sum()),
            "rejections_estimation": int(b["rejected"].sum()),
            "set_estimation": int(b["in_set"].sum()),
        })
    return pd.DataFrame(rows)


def panel_b(full: pd.DataFrame, without: pd.DataFrame) -> pd.DataFrame:
    """Table 5, Panel B: medians over the full sample set and its subsets."""
    member = full["in_set"]
    subsets = [("Full sample set", member)]
    subsets += [(name, member & (full["group"] == name)) for name in config.GROUPS]
    subsets.append(("Compatible with stationarity", member & full["compatible"]))
    rows = [{"set": name, **funds.set_medians(full, mask)} for name, mask in subsets]
    rows.append({"set": "Set without 26 June", **funds.set_medians(without, without["in_set"])})
    table = pd.DataFrame(rows)
    chosen = full[member]
    extra = {
        "latent_speed_q25": chosen["latent_speed"].quantile(0.25),
        "latent_speed_q75": chosen["latent_speed"].quantile(0.75),
        "median_half_life_days": float(np.median(np.log(0.5) / np.log(chosen["phi"]))),
        "set_funds_phi_at_least_099": int((chosen["phi"] >= config.EDGE_PHI).sum()),
        "set_funds_a_at_lower_edge": int((chosen["a"] <= config.EDGE_A).sum()),
        "rejections_outside_0_1": int((full["rejected"] & ~member).sum()),
    }
    for key, value in extra.items():
        table.loc[0, key] = value
    return table


def set_comparison(full: pd.DataFrame, block: pd.DataFrame,
                   wild: pd.DataFrame, without: pd.DataFrame,
                   block_without: pd.DataFrame) -> pd.DataFrame:
    """Selected sets under the variants of the test."""
    reference = full["in_set"]
    variants = {
        "resampled residuals, full sample": full,
        "wild bootstrap, full sample": wild,
        "resampled residuals, without 26 June": without,
        "resampled residuals, estimation block": block,
        "resampled residuals, estimation block without 26 June": block_without,
    }
    rows = []
    for name, table in variants.items():
        medians = funds.set_medians(table, table["in_set"])
        rows.append({
            "variant": name, "rejections": int(table["rejected"].sum()),
            "shared_with_full_set": int((table["in_set"] & reference).sum()), **medians,
        })
    return pd.DataFrame(rows)


def specification_table(frame: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Table S4: one and two persistent components and estimation within windows."""
    members = full.index[full["in_set"]]
    columns = [frame[t].to_numpy() for t in members]
    rows = [{
        "specification": "One persistent component", "observations": len(frame),
        "admissible_pct": 100.0, "transient_pct": 100 * full.loc[members, "transient_share"].median(),
        "latent_speed": full.loc[members, "latent_speed"].median(),
        "apparent_speed": full.loc[members, "kappa"].median(),
    }]
    two = pd.DataFrame(parallel_map(specifications.two_components, [(c,) for c in columns]),
                       index=members)
    ok = two[two["admissible"]]
    rows.append({
        "specification": "Two persistent components", "observations": len(frame),
        "admissible_pct": 100 * two["admissible"].mean(),
        "transient_pct": 100 * ok["transient_share"].median(),
        "latent_speed": ok["latent_speed"].median(), "apparent_speed": np.nan,
        "white_share_pct": 100 * ok["white_share"].median(),
        "one_component_transient_pct_same_funds":
            100 * full.loc[ok.index, "transient_share"].median(),
        "share_above_half_pct": 100 * (ok["transient_share"] > 0.5).mean(),
    })
    names = {2: ("First half", "Second half"),
             4: ("First quarter", "Second quarter", "Third quarter", "Fourth quarter")}
    for parts in config.WINDOW_SPLITS:
        width = len(frame) // parts
        for i in range(parts):
            start = i * width if i < parts - 1 else len(frame) - width
            window = [c[start:start + width] for c in columns]
            result = pd.DataFrame([specifications.window_estimate(w) for w in window])
            rows.append({
                "specification": names[parts][i], "observations": width,
                "admissible_pct": 100 * result["admissible"].mean(),
                "transient_pct": 100 * result["transient_share"].median(),
                "latent_speed": result["latent_speed"].median(),
                "apparent_speed": result["apparent_speed"].median(),
            })
    return pd.DataFrame(rows)


def restriction_share(frame: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Share of the set in which rho(2)/rho(1) = phi is rejected at the 5% level."""
    members = full.index[full["in_set"]]
    pvalues = parallel_map(_restriction, [(frame[t].to_numpy(), j)
                                          for j, t in enumerate(members)])
    return pd.DataFrame([{
        "funds": len(members), "bootstrap_replications": config.RESTRICTION_BOOT,
        "rejected_5pct_share_pct": 100 * np.mean(np.array(pvalues) < config.TEST_LEVEL),
    }])


def _restriction(y: np.ndarray, index: int) -> float:
    return specifications.restriction_test(y, config.RESTRICTION_BOOT, rng_for(43, index))


def plot(full: pd.DataFrame) -> None:
    """Figure 2 (apparent speed by group) and Figure 3 (apparent against latent)."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    rng = np.random.default_rng(config.SEED)
    for i, group in enumerate(config.GROUPS):
        sub = full[full["group"] == group]
        jitter = i + rng.uniform(-0.25, 0.25, len(sub))
        for mask, face in ((sub["compatible"], "C0"), (~sub["compatible"], "none")):
            axes[0].scatter(sub.loc[mask, "kappa"], jitter[mask.to_numpy()],
                            facecolors=face, edgecolors="C0", s=18)
        axes[0].plot([sub["kappa"].median()] * 2, [i - 0.35, i + 0.35], color="black")
    axes[0].axvline(1.0, linestyle="--", color="grey")
    axes[0].set_yticks(range(len(config.GROUPS)), config.GROUPS)
    axes[0].set_xlabel("apparent correction speed 1 - rho_1 per day")
    axes[0].set_title("Apparent speed (filled: compatible with stationarity)")
    chosen = full[full["in_set"]]
    for group in config.GROUPS:
        sub = chosen[chosen["group"] == group]
        axes[1].scatter(sub["kappa"], sub["latent_speed"], s=18, label=group)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("apparent speed")
    axes[1].set_ylabel("latent speed 1 - phi (log scale)")
    axes[1].set_title(f"Full sample set ({len(chosen)} funds)")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    reporting.save_figure(figure, "exp4_speeds")


def main() -> None:
    panel = data_loader.load_etf_panel()
    frame = funds.premium_frame(panel)
    half = config.ESTIMATION_DAYS
    reporting.log(f"exp4: {frame.shape[1]} funds, {len(frame)} days "
                  f"{frame.index[0].date()} to {frame.index[-1].date()}")
    group = panel.info["group"]
    full, nulls = funds.run_tests(frame, group=group)
    reporting.log("exp4: full sample tests done")
    block, _ = funds.run_tests(frame.iloc[:half], group=group)
    reduced = funds.premium_frame(panel, config.EXCLUDED_DATE)
    without, _ = funds.run_tests(reduced, group=group)
    block_without, _ = funds.run_tests(reduced.iloc[:half], group=group)
    reporting.log("exp4: estimation block and 26 June tests done")
    wild, _ = funds.run_tests(frame, method="wild", group=group)
    reporting.log("exp4: wild bootstrap done")

    reporting.save_table(panel_a(full, block), "exp4_table5_panel_a")
    reporting.save_table(panel_b(full, without), "exp4_table5_panel_b")
    comparison = set_comparison(full, block, wild, without, block_without)
    comparison["shared_full_and_estimation"] = int((full["in_set"] & block["in_set"]).sum())
    reporting.save_table(comparison, "exp4_test_variants")
    plot(full)

    values = frame.to_numpy()
    procedure = uncertainty.complete_procedure(values, full, nulls)
    intervals = procedure.quantile([0.025, 0.5, 0.975]).rename_axis("quantile").reset_index()
    intervals["replications"] = len(procedure)
    reporting.save_table(intervals, "exp4_complete_procedure")
    reporting.log("exp4: complete procedure done")

    chosen = frame.loc[:, full["in_set"].to_numpy()].to_numpy()
    schemes = [uncertainty.fixed_set(chosen, scheme, config.FIXED_SET_REPS)
               for scheme in uncertainty.SCHEMES]
    reporting.save_table(pd.DataFrame(schemes), "exp4_table_s5_uncertainty")
    reporting.log("exp4: fixed set schemes done")

    reporting.save_table(specification_table(frame, full), "exp4_table_s4_specifications")
    reporting.save_table(restriction_share(frame, full), "exp4_restriction_test")
    reporting.log("exp4 done")


if __name__ == "__main__":
    main()
