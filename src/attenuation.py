"""Sample level computations of the controlled vector systems (Sections 4.3, 5.2)."""

import numpy as np

from data.generate_synthetic import circulation_system, simulate_var
from src import circulation, config
from src.parallel import rng_for


def latent_system(dimension: int, latent_share: float) -> tuple[np.ndarray, np.ndarray]:
    """(Phi, Sigma) of a cell; the coupling orientation is fixed per cell."""
    return circulation_system(dimension, latent_share,
                              rng_for(8, dimension, round(1000 * latent_share)))


def attenuation_sample(dimension: int, latent_share: float, signal_share: float,
                       size: int, draw: int) -> dict:
    """Observed circulation share, direct Wald test and moment estimator of one sample."""
    phi, sigma = latent_system(dimension, latent_share)
    rng = rng_for(9, dimension, round(1000 * latent_share), round(1000 * signal_share),
                  size, draw)
    y = simulate_var(phi, sigma, size, signal_share, rng)
    terms = circulation.sample_decomposition(y)
    out = {
        "dimension": dimension, "latent_share": latent_share,
        "signal_share": signal_share, "size": size,
        "observed_share": terms.share,
        "predictable_fraction": terms.half_mean_speed + terms.dispersion + terms.circulation,
        "reject": circulation.wald_test(y, 1) <= config.TEST_LEVEL,
        "moment_admissible": False, "moment_share": np.nan,
    }
    if dimension == config.MOMENT_DIMENSION:
        latent = circulation.moment_estimator(y)
        out["moment_admissible"] = latent.admissible
        out["moment_share"] = latent.share
    return out
