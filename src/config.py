"""Parameters of every experiment. Sources cite sections of the paper."""

import numpy as np

# --- General ----------------------------------------------------------------
SEED = 20261230  # base seed of all random number generators; not specified in the paper
N_JOBS = 4  # worker processes; not specified in the paper

# --- State space estimator (Section 4.2) -------------------------------------
PHI_MAX = 0.995  # bound of |phi| under both hypotheses; Section 4.2
A_MIN = 0.01  # lower bound of the signal share a; Section 4.2
PHI_GRID = np.unique(np.concatenate([
    np.linspace(-0.9, 0.9, 19), [-PHI_MAX, -0.95, 0.95, 0.975, 0.99, PHI_MAX],
]))  # coarse grid of phi; grid resolution not specified in the paper
A_GRID = np.array([A_MIN, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6,
                   0.7, 0.8, 0.9, 0.97, 1.0])  # coarse grid of a; not specified in the paper
GRID_STARTS = 3  # coarse points refined; not specified in the paper
GRID_LEVELS = 4  # successive halvings of the refinement step; not specified in the paper
PHI_REFINE_STEP = 0.025  # first step of the phi refinement; not specified in the paper
A_REFINE_STEP = 0.025  # first step of the a refinement; not specified in the paper
AR1_COARSE_STEP = 0.05  # coarse step of the AR(1) grid; not specified in the paper
AR1_LEVELS = 3  # tenfold refinements of the AR(1) grid; not specified in the paper

# --- Tests (Section 4.2) -----------------------------------------------------
TEST_LEVEL = 0.05  # nominal level of the test of a = 1; Section 4.2
FDR_LEVEL = 0.10  # Benjamini-Yekutieli false discovery rate; Section 4.2
BLOCK_LENGTH = 20  # expected block length of stationary bootstraps (days); Sections S3, S8

# --- Controlled univariate systems (Sections 4.3, 5.1; Table S8) -------------
RECOVERY_SIZES = (120, 241, 483, 1000, 5000)  # series lengths; Section 4.3
RECOVERY_REPS = 200  # replications per cell; Section 4.3
RECOVERY_REPS_LONG = 100  # replications at T = 5000; Section 4.3
RECOVERY_BOOT = 199  # null replications of each test; Section 4.3
COVERAGE_SIZE = 483  # series length of the coverage study; Section 4.3
COVERAGE_SAMPLES = 150  # samples of the coverage study; Section 4.3
COVERAGE_BOOT = 199  # model based bootstrap replications; Section 4.3
COVERAGE_DESIGNS = ("D2", "D5", "D6")  # processes with coverage reported; Table 1
D1_PHI = 0.16  # AR(1) coefficient of D1; Section 4.3
D2_PHI = 0.93  # persistent coefficient of D2; Section 4.3
D2_SHARE = 0.19  # variance of the persistent component of D2; Section 4.3
D3_PHIS = (0.97, 0.70)  # persistent coefficients of D3; Section 4.3
D3_VARIANCES = (0.10, 0.15)  # component variances of D3; Section 4.3
D4_SWITCH = 0.02  # switching probability per period of D4; Section 4.3
D5_NOISE_PHI = 0.30  # autoregressive coefficient of the noise of D5; Section 4.3
GARCH_ALPHA = 0.10  # ARCH coefficient of D6/D7 and GARCH nulls; not specified in the paper
GARCH_BETA = 0.85  # GARCH coefficient; not specified in the paper
T_DF = 5  # degrees of freedom of Student t shocks; Section 4.3
BURN_IN = 500  # discarded initial observations of simulated series; not specified in the paper

# --- Size and power calibration (Sections 4.3, 5.1; Tables S13-S15) ----------
NULL_PHIS = (0.02, 0.5, 0.95)  # AR(1) coefficients of the null designs; Section 4.3
NULL_INNOVATIONS = ("gaussian", "student", "garch")  # Section 4.3
CALIBRATION_SIZES = (241, 483, 5293)  # series lengths; Section 4.3
CALIBRATION_REPS = 300  # samples per design; Section 4.3
CALIBRATION_REPS_LONG_NULL = 100  # samples per null design at T = 5293; Section 4.3
CALIBRATION_REPS_LONG_ALT = 50  # samples per alternative at T = 5293; Section 4.3
CALIBRATION_BOOT = 199  # null replications per test; Section 4.3
WILD_REPS_LONG_NULL = 60  # wild bootstrap samples per null at T = 5293; Table 2
WILD_REPS_LONG_ALT = 40  # wild bootstrap samples per alternative at T = 5293; Table 2
ALTERNATIVES = ("white_0.19", "white_0.05", "rw_white", "rw_ar", "two_ar")  # Section 4.3
ALT_PHI = 0.93  # persistent coefficient of the alternatives; Section 4.3
ALT_SHARES = (0.05, 0.19)  # signal shares of the alternatives; Section 4.3
RW_INNOVATION_VAR = 0.001  # variance of the random walk mean innovation; not specified in the paper
RW_AR_PHI = 0.5  # AR coefficient added to the random walk mean; not specified in the paper
TWO_PHIS = (0.97, 0.30)  # coefficients of the two component design; Section 4.3
TWO_VARIANCES = (0.3, 0.7)  # component variances of the two component design; not specified in the paper
PANEL_SERIES = 153  # series per panel; Section 4.3
PANEL_LENGTH = 483  # observations per series; Section 4.3
PANEL_ALTERNATIVES = 115  # series with a transient component; Section 4.3
PANEL_COUNT = 8  # panels per design; Section 4.3
PANEL_BOOT = 999  # null replications per series; Section 4.3
PANEL_COMMON_WEIGHT = 0.5  # variance share of the common shock; not specified in the paper
PANEL_COMMON_WEIGHT_SENSITIVITY = 0.25  # second share run for comparison; not specified in the paper
EDGE_PHI = 0.99  # edge of phi reported as boundary estimate; Section 4.3
EDGE_A = 0.011  # edge of a reported as boundary estimate; Section 4.3

# --- Attenuation of circulation (Sections 4.3, 5.2; Tables 3, S9, S10) -------
VAR_SPEED = 0.07  # common latent correction speed; Section 4.3
CIRCULATION_SHARES = (0.0, 0.01, 0.05, 0.10, 0.20)  # latent circulation shares; Section S5
SIGNAL_SHARES = (1.0, 0.8, 0.5, 0.2, 0.05)  # signal share a of the observed system; Section S5
VAR_DIMENSIONS = (2, 5, 10)  # dimensions; Section 4.3
VAR_SIZES = (241, 483, 1000, 5000)  # series lengths; Section 4.3
VAR_REPS = 200  # samples per cell; Section S5
VAR_REPS_LONG = 100  # samples per cell at T = 5000; Section S5
MOMENT_SIGNAL_SHARES = (0.2, 0.5)  # signal shares of the moment estimator study; Section S5
MOMENT_DIMENSION = 5  # dimension of the moment estimator study; Section 4.3

# --- ETF premium panel (Section 4.1) -----------------------------------------
DATA_REPOSITORY = "https://github.com/daggerok/SPDR"  # public archive; Section 4.1
DATA_COMMIT = "34e9595519b2ead034fc614f06442f3db4976a97"  # pinned commit; Section 4.1
SAMPLE_START = "2025-01-02"  # first trading day; Section 4.1
SAMPLE_END = "2026-12-04"  # last trading day; Section 4.1
SAMPLE_DAYS = 483  # trading days; Section 4.1
ESTIMATION_DAYS = 241  # first half is the estimation block; Section 4.2
EXCLUDED_DATE = "2026-06-26"  # date treated as missing in robustness runs; Section 4.2
INTERNATIONAL_NAME_RULE = (
    "International", "Global", "World", "ex-US", "ex-China", "Emerging", "EAFE",
    "ACWI", "Europe", "EURO STOXX", "China", "Asia",
)  # name fragments of international equity funds; rule not spelled out in the paper
GROUPS = ("US equity", "International equity", "Fixed income", "Alternative and multi-asset")

# --- ETF decomposition (Sections 4.2, 5.3; Tables 5, S3-S5) ------------------
FUND_BOOT = 999  # null replications of each fund test ("as in the application"); Section 4.3
UNCERTAINTY_REPS = 499  # complete procedure replications; Section 4.2
FIXED_SET_REPS = 1999  # fixed set model based replications; Section S2
WINDOW_SPLITS = (2, 4)  # halves and quarters; Section S3
RESTRICTION_BOOT = 199  # bootstrap replications of the autocorrelation restriction test; not specified
SLOW_COMPONENT_CUTOFF = 0.5  # components with |phi| below this are transient; Section S3

# --- Economic identification (Sections 4.4, 5.3; Table 6) --------------------
CREATION_HORIZONS = (1, 5)  # days ahead of the change of shares outstanding; Section 4.4
BENCHMARK_FUND = "SPY"  # fund whose NAV return is the domestic market return; Section 4.4

# --- Horizon profile (Sections 4.4, 5.4; Figure 4) ----------------------------
HORIZONS = (1, 2, 5, 10, 20, 60)  # trading days; Section 4.4
HORIZON_BOOT = 999  # synchronized block bootstrap replications; Figure 4

# --- Forecast comparison (Sections 4.4, 5.5; Table 7) ------------------------
FORECAST_HORIZONS = (1, 5, 20)  # trading days; Section 4.4
AR_MAX_ORDER = 5  # maximum order of the BIC autoregression; Section 4.4
FORECAST_BOOT = 999  # synchronized block bootstrap replications; not specified in the paper
FORECAST_SEED_CHECKS = 20  # bootstrap seeds of the interval sensitivity check; not specified in the paper
NEWEY_WEST_RULE = 4.0  # lag = floor(c (n / 100)^(2/9)); not specified in the paper
PREDICTED_LINEAR_BOOT = 1999  # synchronized bootstrap of the linear benchmark; Table S2

# --- Circulation in observed families (Sections 4.4, S4, S9; Table 4) --------
SELECT_SECTOR = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
N_COMPONENTS = 5  # principal components per fund group; Section 4.4
DIRECT_LAGS = (1, 5)  # lags of the direct test of A_h = 0; Section 4.4
DIRECT_BOOT = 999  # block bootstrap replications of the direct test; not specified in the paper
NULL_BOOT = 1999  # null model bootstrap replications for the funds; Table S7
NULL_BOOT_FX = 999  # null model bootstrap replications for the currency gaps; Table S7
SIZE_SAMPLES = 300  # samples of the size study; Section 4.4
SIZE_BOOT = 199  # bootstrap replications in the size study; Section 4.4
ORIENTATIONS = 6  # orientations of the antisymmetric coupling; Section 4.4
POWER_SHARES = (0.005, 0.01, 0.02, 0.05)  # fund coupling shares; Table S18
POWER_SHARES_FX = (0.001, 0.0025, 0.005, 0.01)  # currency coupling shares; Table S18
POWER_SAMPLES = 100  # samples per orientation (funds); Table S18
POWER_SAMPLES_FX = 40  # samples per orientation (currency); Table S18
INVERSION_GRID = np.round(np.concatenate([
    np.arange(0.0, 0.01, 0.0005), np.arange(0.01, 0.03, 0.001),
    np.arange(0.03, 0.10001, 0.0025),
]), 6)  # population circulation shares of the test inversion; grid not specified
INVERSION_SAMPLES = 200  # simulated samples per share and orientation; not specified
PERCENTILE_BOOT = 999  # synchronized stationary bootstrap of the share; Table 4
MOMENT_BOOT = 499  # block bootstrap of the moment estimator; Table 4
AR_NULL_MAX_ORDER = 5  # maximum order of the higher order reversible null; Section S4
CLIP_ROBUST_SD = 10.0  # clipping of the limited currency gaps (robust s.d.); Table 4

# --- Large displacements (Sections 4.4, 5.7; Table 8) ------------------------
DISPLACEMENT_QUANTILE = 0.90  # quantile of |standardized deviation|; Section 4.4
DISPLACEMENT_HORIZONS = (1, 5, 10, 20)  # trading days; Section 4.4
DISPLACEMENT_BOOT = 999  # fund resampling replications; not specified in the paper

# --- Drifting and shifting means (Sections 4.4, S7; Table S12) ---------------
BREAK_RANGE = (0.15, 0.85)  # admissible break dates as fraction of the sample; Section 4.4
BREAK_BIC_EXTRA = 2  # parameters M2 adds to M0 in BIC (second mean, date); not specified in the paper
BREAK_BIC_EXTRA_SENSITIVITY = (1, 2, 3)  # counts compared in exp10; not specified in the paper
DRIFT_PHI_STARTS = (-0.5, 0.2, 0.6, 0.85, 0.95)  # starting values of M1; not specified
DIFFUSE_VARIANCE = 1e7  # prior variance of the diffuse mean state (unit series variance)
PROFILE_SPEEDS = np.round(np.concatenate([
    np.arange(0.005, 0.05, 0.005), np.arange(0.05, 0.3, 0.01), np.arange(0.3, 1.0, 0.05),
    [0.95],
]), 4)  # grid of latent speeds 1 - phi of the likelihood profile; not specified

# --- Currency parity gaps (Sections 4.1, 5.6; Table S11) ----------------------
CROSSES = (
    "AUDCAD", "AUDJPY", "AUDNZD", "CADCHF", "CADJPY", "CHFJPY", "EURAUD", "EURCAD",
    "EURCHF", "EURGBP", "EURJPY", "EURNOK", "EURPLN", "EURSEK", "GBPAUD", "GBPCAD",
    "NOKSEK",
)  # 17 cross rates; Table S11
DOLLAR_PAIRS = (
    "AUDUSD", "EURUSD", "GBPUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY", "USDNOK",
    "USDPLN", "USDSEK",
)  # 10 dollar rates, the currencies of the 17 crosses; Section 4.1
FX_START = "2003-01-01"  # start of the main currency sample; Section 4.1
FX_END = "2023-07-31"  # end of the currency sample (July 2023); Section 4.1
FX_ESTIMATION_DAYS = 2646  # length of the estimation block; Section 4.1
FX_DAYS_PAPER = 5293  # days of the main sample; Section 4.1
FX_MASSIVE_START = "2009-09-25"  # first day of Massive forex daily bars
FX_BOOT = 999  # null replications of each currency test; Table S11
FX_APPARENT_BOOT = 999  # synchronized stationary bootstrap of the apparent speeds; not specified
POSITIVE_CONTROL_RATIOS = (0.25, 1.0)  # added noise variance / series variance; Section 4.4
POSITIVE_CONTROL_DRAWS = 20  # noise draws per series; Section 4.4
