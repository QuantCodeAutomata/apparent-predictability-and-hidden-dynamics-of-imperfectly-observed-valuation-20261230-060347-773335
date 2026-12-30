"""Sample level computations of the controlled univariate systems (Sections 4.3, 5.1).

Every sample is identified by integer keys so that results do not depend on the
order of execution in the worker processes.
"""

import numpy as np

from data.generate_synthetic import simulate_alternative, simulate_design, simulate_null_design
from src import config, inference
from src import statespace as ss
from src.parallel import rng_for

DESIGNS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")
POPULATION = {  # transient share and slowest persistent speed of each process (Table 1)
    "D1": (0.0, np.nan), "D2": (0.98, 0.07), "D3": (0.94, 0.03), "D4": (0.99, 0.04),
    "D5": (0.98, 0.07), "D6": (0.98, 0.07), "D7": (0.0, np.nan),
}


def recovery_sample(design: str, size: int, draw: int) -> dict:
    """Test and estimate one series of a controlled process."""
    y = simulate_design(design, size, rng_for(1, DESIGNS.index(design), size, draw))
    test = inference.lr_test(y, config.RECOVERY_BOOT,
                             rng_for(2, DESIGNS.index(design), size, draw), sequential=True)
    fit = test.state_space
    return {
        "design": design, "size": size, "draw": draw,
        "reject": inference.rejects(test.pvalue),
        "transient_share": ss.transient_share(fit.phi, fit.a),
        "speed": 1.0 - fit.phi,
    }


def coverage_sample(design: str, draw: int) -> dict:
    """Whether the model based bootstrap interval covers the true latent speed."""
    size = config.COVERAGE_SIZE
    y = simulate_design(design, size, rng_for(1, DESIGNS.index(design), size, draw))
    state_space, _ = inference.estimate(y)
    low, high = inference.latent_speed_interval(
        y, state_space, config.COVERAGE_BOOT, rng_for(3, DESIGNS.index(design), draw))
    truth = POPULATION[design][1]
    return {"design": design, "draw": draw,
            "covered": bool(low - 1e-9 <= truth <= high + 1e-9)}


def null_labels() -> list:
    """(label, phi, innovation kind) of the AR(1) null designs."""
    return [(f"AR(1) {phi} {kind}", phi, kind)
            for kind in config.NULL_INNOVATIONS for phi in config.NULL_PHIS]


def calibration_series(design: str, size: int, draw: int) -> np.ndarray:
    """One series of a null design (label of null_labels) or of an alternative."""
    labels = [label for label, _, _ in null_labels()]
    if design in labels:
        key = labels.index(design)
        _, phi, kind = null_labels()[key]
        return simulate_null_design(phi, kind, size, rng_for(4, key, size, draw))
    key = 100 + config.ALTERNATIVES.index(design)
    return simulate_alternative(design, size, rng_for(4, key, size, draw))


def calibration_sample(design: str, size: int, draw: int, method: str) -> dict:
    """Test of a = 1 for one series; ``method`` is "resample" or "wild"."""
    y = calibration_series(design, size, draw)
    seed = sum(map(ord, design))
    test = inference.lr_test(y, config.CALIBRATION_BOOT, rng_for(5, seed, size, draw),
                             method=method, sequential=True)
    fit = test.state_space
    return {
        "design": design, "size": size, "draw": draw, "method": method,
        "reject": inference.rejects(test.pvalue), "phi": fit.phi, "a": fit.a,
    }


def panel_series_test(y: np.ndarray, panel: int, series: int) -> tuple[float, float]:
    """(p-value, phi) of one panel series with PANEL_BOOT null replications; p-values
    above TEST_LEVEL are lower bounds, which leaves the Benjamini-Yekutieli decisions
    at FDR_LEVEL unchanged."""
    test = inference.lr_test(y, config.PANEL_BOOT, rng_for(6, panel, series),
                             sequential=True)
    return test.pvalue, test.state_space.phi
