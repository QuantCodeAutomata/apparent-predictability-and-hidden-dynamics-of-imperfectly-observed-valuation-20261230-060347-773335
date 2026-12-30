# Results

Replication of Alejandro Rodríguez Domínguez and Miquel Noguer i Alonso, "Apparent
predictability and hidden dynamics of imperfectly observed valuation gaps",
arXiv:2612.46849v1 [q-fin.PM], 2026.

All simulation and resampling counts are those of the paper (full configuration; none was
reduced). Each replicated value below comes from a CSV file in `results/`.

**Verdicts.** *Reproduced*: equal to the paper at the printed precision, inside a stated
interval, or within 10% with the same sign. *Not reproduced*: opposite sign, more than 50%
away, or a qualitative statement that does not hold. *Partially reproduced*: everything else.
356 compared values: 285 reproduced, 44 partially reproduced, 27 not reproduced.

## Recovery of persistent and transient components in controlled univariate systems

Seven data generating processes with unit variance (Section 4.3), five sample sizes, 200
samples per cell (100 at T=5000), 199 null replications per test, and a 199 replication model
based bootstrap in 150 samples for coverage. Table 1; all sizes (Table S8) are in
`exp1_recovery.csv`, figure `exp1_recovery.png`. Synthetic data.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| D1, T=483, rejection % | 4 | 4.0 | reproduced |
| D1, T=483, transient share % | 0 | 0.0 | reproduced |
| D2, T=483, rejection % | 98 | 97.5 | reproduced |
| D2, T=483, transient share % | 98 | 98.1 | reproduced |
| D2, T=483, latent speed | 0.08 | 0.081 | reproduced |
| D2, T=483, RMSE | 0.06 | 0.070 | partially reproduced |
| D2, T=483, coverage % | 93 | 92.0 | reproduced |
| D3, T=483, rejection % | 94 | 94.5 | reproduced |
| D3, T=483, transient share % | 97 | 96.9 | reproduced |
| D3, T=483, latent speed | 0.11 | 0.123 | partially reproduced |
| D3, T=483, RMSE | 0.13 | 0.134 | reproduced |
| D4, T=483, rejection % | 100 | 100.0 | reproduced |
| D4, T=483, transient share % | 99 | 99.0 | reproduced |
| D4, T=483, latent speed | 0.05 | 0.047 | reproduced |
| D4, T=483, RMSE | 0.04 | 0.038 | reproduced |
| D5, T=483, rejection % | 50 | 56.0 | partially reproduced |
| D5, T=483, transient share % | 53 | 51.7 | reproduced |
| D5, T=483, latent speed | 0.32 | 0.341 | reproduced |
| D5, T=483, RMSE | 0.25 | 0.262 | reproduced |
| D5, T=483, coverage % | 0 | 2.7 | not reproduced |
| D6, T=483, rejection % | 95 | 93.0 | reproduced |
| D6, T=483, transient share % | 98 | 98.0 | reproduced |
| D6, T=483, latent speed | 0.08 | 0.082 | reproduced |
| D6, T=483, RMSE | 0.08 | 0.070 | partially reproduced |
| D6, T=483, coverage % | 85 | 87.3 | reproduced |
| D7, T=483, rejection % | 12 | 7.5 | partially reproduced |
| D7, T=483, transient share % | 0 | 0.0 | reproduced |
| D1, T=5000, rejection % | 7 | 2.0 | not reproduced |
| D1, T=5000, transient share % | 12 | 0.0 | not reproduced |
| D2, T=5000, rejection % | 100 | 100.0 | reproduced |
| D2, T=5000, transient share % | 98 | 98.3 | reproduced |
| D2, T=5000, latent speed | 0.07 | 0.070 | reproduced |
| D3, T=5000, rejection % | 100 | 100.0 | reproduced |
| D3, T=5000, transient share % | 98 | 97.7 | reproduced |
| D3, T=5000, latent speed | 0.10 | 0.095 | reproduced |
| D4, T=5000, rejection % | 100 | 100.0 | reproduced |
| D4, T=5000, transient share % | 99 | 99.1 | reproduced |
| D4, T=5000, latent speed | 0.04 | 0.041 | reproduced |
| D5, T=5000, rejection % | 100 | 100.0 | reproduced |
| D5, T=5000, transient share % | 58 | 58.6 | reproduced |
| D5, T=5000, latent speed | 0.38 | 0.367 | reproduced |
| D6, T=5000, rejection % | 100 | 100.0 | reproduced |
| D6, T=5000, transient share % | 98 | 98.4 | reproduced |
| D6, T=5000, latent speed | 0.07 | 0.070 | reproduced |
| D7, T=5000, rejection % | 15 | 19.0 | partially reproduced |
| D7, T=5000, transient share % | 10 | 10.4 | reproduced |

The components are recovered under the assumed model (D2, D3, D4, D6). Autocorrelated noise
(D5) defeats the procedure with the signature the paper reports: a high latent speed and a
transient share near one half.

## Size and power calibration of the test for a transient component

AR(1) nulls with Gaussian, Student t(5) and GARCH-t innovations, five alternatives, residual
resampling and the recursive design wild bootstrap, and panels of 153 series with
Benjamini-Yekutieli control (Tables 2, S13-S15). Files `exp2_size_power.csv`,
`exp2_panel_fdr.csv`, `exp2_rejection_rates.png`. Synthetic data.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Gaussian and t nulls, resampled, T=483, rejection % (min to max) | 1 to 7 | 3.0 to 7.0 | reproduced |
| GARCH-t nulls, resampled, T=483, rejection % (min to max) | 7 to 15 | 10.0 to 11.0 | reproduced |
| GARCH-t nulls, wild, T=483, rejection % (min to max) | 2 to 5 | 4.0 to 6.3 | partially reproduced |
| Power, share 0.19, wild, T=483 (%) | 98 | 97.3 | reproduced |
| Power, share 0.05, wild, T=483 (%) | 45 | 45.3 | reproduced |
| Random walk mean + white, T=483 (%) | 76 | 75.7 | reproduced |
| Two persistent components, T=483 (%) | 81 | 83.3 | reproduced |
| Random walk mean + AR(1), T=483 (%) | 17 | 17.0 | reproduced |
| All-null panels, false discovery proportion (%) | 0 | 12.5 | not reproduced |
| 115-series panels, false discovery proportion, family (%) | 1.5 | 0.47 | not reproduced |
| 115-series panels, false discovery proportion, 0<phi<1 subset (%) | 1.2 | 0.47 | not reproduced |

The last three power rows are not independent evidence: the paper does not specify the
parameters of these designs, and they were set so that rejection rates are close to Table 2.

## Attenuation of circulation under imperfect observation in controlled vector systems

Latent VAR(1) with identity covariance and common speed 0.07, observed with proportional white
noise; dimensions 2, 5 and 10 (Tables 3, S9, S10). Files `exp3_attenuation.csv`,
`exp3_attenuation.png`. Synthetic data.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| d=5, share 20%, a=1, T=483: median estimated share (%) | 21 | 19.7 | reproduced |
| same: Wald rejection (%) | 91 | 93.5 | reproduced |
| a=0.8: population observed share (%) | 1.2 | 1.18 | reproduced |
| a=0.8, T=483: Wald rejection (%) | 40 | 40.0 | reproduced |
| a=0.5: population observed share (%) | 0.11 | 0.107 | reproduced |
| a=0.5, T=483: Wald rejection (%) | 6 | 6.5 | reproduced |
| a=0.5, T=5000: Wald rejection (%) | 87 | 91.0 | reproduced |
| No circulation, a=1, T=483: median estimated share (%) | 6.8 | 7.19 | reproduced |
| Population predictable fraction, a=1 (%) | 3.5 | 3.50 | reproduced |
| Population predictable fraction, a=0.2 (%) | 40.7 | 40.70 | reproduced |
| Population predictable fraction, a=0.05 (%) | 47.7 | 47.67 | reproduced |
| Moment estimator, a=0.5, T=5000, latent 20%: median (%) | 21 | 22.2 | reproduced |
| Moment estimator, a=0.5, T=5000, latent 5%: median (%) | 12 | 11.0 | reproduced |
| Moment estimator, a=0.2, T=5000: median over latent 1-20% (%) | 23 | 23.7 | reproduced |
| Moment estimator, a=0.2, T=483: admissible samples (%) | 24 | 22.4 | reproduced |

In dimension 10 the Wald test rejects far above 5% without circulation at a few hundred
observations, as the paper reports.

## Persistent and transient decomposition of daily ETF premiums to net asset value

State Street premiums from the public archive `daggerok/SPDR` at the commit the paper names,
153 funds with complete histories over the 483 trading days from 2025-01-02 to 2026-12-04,
first 241 days as the estimation block. Table 5 and Tables S4, S5; files `exp4_*.csv`,
`exp4_speeds.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| US equity: median apparent speed | 0.87 | 0.869 | reproduced |
| US equity: rejections (FDR 10%) | 55 | 55.0 | reproduced |
| US equity: full sample set | 55 | 55.0 | reproduced |
| International equity: median apparent speed | 1.07 | 1.072 | reproduced |
| International equity: rejections (FDR 10%) | 13 | 13.0 | reproduced |
| International equity: full sample set | 7 | 7.0 | reproduced |
| Fixed income: median apparent speed | 0.80 | 0.805 | reproduced |
| Fixed income: rejections (FDR 10%) | 44 | 45.0 | reproduced |
| Fixed income: full sample set | 44 | 45.0 | reproduced |
| Alternative and multi-asset: median apparent speed | 0.97 | 0.972 | reproduced |
| Alternative and multi-asset: rejections (FDR 10%) | 10 | 10.0 | reproduced |
| Alternative and multi-asset: full sample set | 9 | 9.0 | reproduced |
| All funds: median apparent speed | 0.87 | 0.875 | reproduced |
| Smallest apparent speed | 0.05 | 0.049 | reproduced |
| Largest apparent speed | 1.19 | 1.186 | reproduced |
| KPSS rejections | 82 | 82.0 | reproduced |
| Funds compatible with stationarity | 71 | 71.0 | reproduced |
| Rejections of no transient component | 122 | 123.0 | reproduced |
| Full sample set | 115 | 116.0 | reproduced |
| Ex ante set | 89 | 85.0 | reproduced |
| Median apparent speed (full set) | 0.84 | 0.837 | reproduced |
| Median latent speed | 0.07 | 0.068 | reproduced |
| Latent speed, lower quartile | 0.04 | 0.036 | reproduced |
| Latent speed, upper quartile | 0.11 | 0.111 | reproduced |
| Median apparent/latent ratio | 11.2 | 11.36 | reproduced |
| Median signal share (%) | 19 | 18.8 | reproduced |
| Median transient share (%) | 98 | 98.4 | reproduced |
| Median half life (days) | 10 | 9.8 | reproduced |
| Set funds with phi >= 0.99 | 3 | 8.0 | not reproduced |
| US equity: latent speed | 0.07 | 0.072 | reproduced |
| International equity: latent speed | 0.05 | 0.052 | reproduced |
| Fixed income: latent speed | 0.08 | 0.086 | reproduced |
| Alternative: latent speed | 0.04 | 0.036 | reproduced |
| US equity: transient share (%) | 99 | 98.6 | reproduced |
| Fixed income: transient share (%) | 96 | 95.8 | reproduced |
| Compatible funds: latent speed | 0.10 | 0.102 | reproduced |
| Without 26 June: set size | 113 | 115.0 | reproduced |
| Without 26 June: latent speed | 0.06 | 0.056 | reproduced |
| Without 26 June: transient share (%) | 98 | 98.4 | reproduced |
| Complete procedure: set size, 2.5% | 81 | 81.0 | reproduced |
| Complete procedure: set size, 97.5% | 115 | 114.0 | reproduced |
| Complete procedure: median Jaccard | 0.80 | 0.793 | reproduced |
| Complete procedure: latent speed, 2.5% | 0.05 | 0.052 | reproduced |
| Complete procedure: latent speed, 97.5% | 0.11 | 0.105 | reproduced |
| Wild bootstrap: rejections | 102 | 106.0 | reproduced |
| Wild bootstrap: latent speed | 0.07 | 0.066 | reproduced |
| Restriction rho(2)/rho(1)=phi rejected (% of funds) | 8 | 8.6 | reproduced |
| Two components: median transient share (%) | 85 | 85.1 | reproduced |
| Quarters: lowest transient share (%) | 80 | 79.8 | reproduced |
| Quarters: highest transient share (%) | 91 | 91.0 | reproduced |
| Quarters: lowest latent speed | 0.09 | 0.095 | reproduced |
| Quarters: highest latent speed | 0.23 | 0.178 | partially reproduced |

## Economic identification of the components: creations/redemptions, NAV asynchrony, and fund characteristics

Same archive and full sample set as above (Table 6). Fixed effects regressions of the change
in log shares outstanding on the standardized filtered components with date clustered errors;
fund by fund regressions on the SPY net asset value return; cross fund regressions with
robust errors (114 funds with all characteristics). Files `exp5_table6_panel_*.csv`,
`exp5_creations.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| 5 days: persistent coefficient (%) | 0.324 | 0.3259 | reproduced |
| 5 days: transient coefficient (%) | 0.072 | 0.0670 | reproduced |
| 5 days: t of difference | 5.63 | 5.843 | reproduced |
| 5 days: observations | 54855 | 55332.0 | reproduced |
| 1 day: persistent coefficient (%) | 0.079 | 0.0779 | reproduced |
| 1 day: transient coefficient (%) | 0.066 | 0.0648 | reproduced |
| 1 day: t of difference | 0.66 | 0.662 | reproduced |
| International equity, 5 days: t of difference | 8.37 | 8.362 | reproduced |
| Fixed income, 5 days: t of difference | 5.24 | 5.652 | reproduced |
| US equity, 5 days: t of difference | 1.84 | 1.831 | reproduced |
| Without 26 June, 5 days: t of difference | 5.31 | 6.036 | partially reproduced |
| International equity: transient on SPY NAV return | 0.26 | 0.264 | reproduced |
| International equity: transient R2 (%) | 43 | 43.0 | reproduced |
| International equity: persistent R2 (%) | 2 | 1.9 | reproduced |
| International equity: previous day return | -0.03 | -0.028 | reproduced |
| Fixed income: transient R2 (%) | 12 | 11.0 | reproduced |
| US equity: transient R2 (%) | 2 | 1.7 | reproduced |
| transient s.d.: log_net_assets coefficient | -0.09 | -0.081 | reproduced |
| transient s.d.: log_net_assets t | -3.0 | -2.47 | partially reproduced |
| transient s.d.: log_holdings coefficient | 0.16 | 0.166 | reproduced |
| transient s.d.: log_holdings t | 3.2 | 3.00 | reproduced |
| transient s.d.: International equity coefficient | 2.40 | 2.452 | reproduced |
| transient s.d.: International equity t | 9.6 | 9.83 | reproduced |
| transient s.d.: Fixed income coefficient | 0.53 | 0.463 | partially reproduced |
| transient s.d.: Fixed income t | 2.8 | 2.18 | partially reproduced |
| transient s.d.: Alternative and multi-asset coefficient | 1.26 | 1.187 | reproduced |
| transient s.d.: Alternative and multi-asset t | 3.8 | 3.35 | partially reproduced |
| persistent s.d.: log_net_assets coefficient | -0.20 | -0.225 | partially reproduced |
| persistent s.d.: log_net_assets t | -5.8 | -5.51 | reproduced |
| persistent s.d.: log_holdings coefficient | 0.18 | 0.217 | partially reproduced |
| persistent s.d.: log_holdings t | 3.0 | 2.96 | reproduced |
| persistent s.d.: International equity coefficient | 1.88 | 1.790 | reproduced |
| persistent s.d.: International equity t | 6.6 | 5.96 | reproduced |
| persistent s.d.: Fixed income coefficient | 0.76 | 0.691 | reproduced |
| persistent s.d.: Fixed income t | 3.5 | 2.84 | partially reproduced |
| persistent s.d.: Alternative and multi-asset coefficient | 0.93 | 0.868 | reproduced |
| persistent s.d.: Alternative and multi-asset t | 3.0 | 2.70 | partially reproduced |

## Identification across horizons: out of sample horizon profile of autocorrelations

Parameters from the estimation block for the ex ante set (85 funds here, 89 in the paper),
realized autocorrelations in the evaluation block, synchronized block bootstrap with 999
replications (Figure 4). Files `exp6_horizon_profile.csv`, `exp6_half_lives.csv`,
`exp6_horizon_profile.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Ex ante, h=1: realized | 0.15 | 0.150 | reproduced |
| Ex ante, h=1: state space | 0.20 | 0.199 | reproduced |
| Ex ante, h=1: AR(1) | 0.19 | 0.184 | reproduced |
| Ex ante, h=5: realized | 0.13 | 0.126 | reproduced |
| Ex ante, h=5: interval low | 0.08 | 0.079 | reproduced |
| Ex ante, h=5: interval high | 0.16 | 0.172 | reproduced |
| Ex ante, h=5: state space | 0.14 | 0.148 | reproduced |
| Ex ante, h=5: AR(1) below 0.01 | 0.00 | 0.000 | reproduced |
| Ex ante, h=10: realized | 0.11 | 0.102 | reproduced |
| Ex ante, h=10: state space | 0.11 | 0.111 | reproduced |
| Ex ante, h=10: funds closer to state space (%) | 74 | 72.9 | reproduced |
| Ex ante, h=10: funds above AR(1) prediction (%) | 97 | 96.5 | reproduced |
| Ex ante, h=20: realized | 0.03 | 0.021 | partially reproduced |
| Ex ante, h=60: realized | -0.04 | -0.045 | reproduced |
| Fixed income, h=5: realized | 0.29 | 0.317 | reproduced |
| Fixed income, h=5: state space | 0.22 | 0.245 | partially reproduced |
| Fixed income, h=10: realized | 0.24 | 0.225 | reproduced |
| Fixed income, h=20: realized | 0.09 | 0.058 | partially reproduced |
| Fixed income, h=60: realized | -0.07 | -0.060 | partially reproduced |
| Median half life, AR(1) (days) | 0.4 | 0.41 | reproduced |
| Median half life, persistent component (days) | 12 | 12.0 | reproduced |

## Out of sample forecast comparison against competitive benchmarks

Seven forecasting models frozen on the estimation block, horizons of 1, 5 and 20 days, and the
linear benchmark of Proposition 1 (Table 7, Tables S2, S3). Files `exp7_*.csv`,
`exp7_linear_benchmark.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Ex ante R2_OS, h=1, mean (%) | 37.3 | 37.30 | reproduced |
| Ex ante R2_OS, h=1, ar1 (%) | 38.2 | 38.02 | reproduced |
| Ex ante R2_OS, h=1, ar_bic (%) | 38.3 | 38.46 | reproduced |
| Ex ante R2_OS, h=1, arma11 (%) | 41.2 | 41.30 | reproduced |
| Ex ante R2_OS, h=1, local_level (%) | 41.1 | 41.00 | reproduced |
| Ex ante R2_OS, h=1, state_space (%) | 41.5 | 41.55 | reproduced |
| Ex ante R2_OS, h=20, lowest of the six models (%) | 42 | 41.2 | reproduced |
| Ex ante R2_OS, h=20, highest (%) | 44 | 43.9 | reproduced |
| Loss of ar1 vs state space, h=1 (% of Q) | 3.22 | 3.569 | partially reproduced |
| Loss of ar1: interval low | 1.65 | 1.747 | reproduced |
| Loss of ar1: interval high | 5.01 | 5.306 | reproduced |
| Loss of ar_bic vs state space, h=1 (% of Q) | 1.99 | 2.322 | partially reproduced |
| Loss of ar_bic: interval low | 1.38 | 1.450 | reproduced |
| Loss of ar_bic: interval high | 3.19 | 3.186 | reproduced |
| Loss of local_level vs state space, h=1 (% of Q) | 0.76 | 0.803 | reproduced |
| Loss of local_level: interval low | 0.14 | 0.221 | not reproduced |
| Loss of local_level: interval high | 1.37 | 1.269 | reproduced |
| Loss of ARMA(1,1) vs state space, h=1 (% of Q) | -0.01 | -0.001 | reproduced |
| Loss of local level, h=20 (% of Q) | 1.47 | 1.696 | partially reproduced |
| Local level loss at h=20 not significant (interval low) | 0.00 | 0.030 | not reproduced |
| Linear benchmark, US equity: median realized minus predicted | 0.008 | 0.0084 | reproduced |
| Linear benchmark, fixed income: median difference | -0.145 | -0.1439 | reproduced |
| Fixed income difference: interval low | -0.400 | -0.3684 | reproduced |
| Fixed income difference: interval high | 0.007 | -0.0047 | not reproduced |
| State space gain over linear, ex ante (% of Q) | 3.2 | 3.57 | partially reproduced |
| Funds with a positive gain (%) | 88 | 88.2 | reproduced |
| Fixed income gain (% of Q) | 9.8 | 9.72 | reproduced |
| Clark-West rejections after FDR control | 56 | 55.0 | reproduced |

## Circulation in families of observed gaps: direct tests, null model checks, power, and upper confidence bounds by test inversion

Seven families (Table 4): Select Sector premiums, five principal components of each of four
fund groups, and the 17 currency gaps with and without clipping at ten robust standard
deviations. Null model diagnostics, size and power are in `exp8_null_diagnostics.csv`,
`exp8_size.csv` and `exp8_power.csv` (Tables S16-S18); `exp8_circulation_bounds.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Select Sector funds: half mean speed % | 46.6 | 46.61 | reproduced |
| Select Sector funds: speed dispersion % | 1.0 | 1.03 | reproduced |
| Select Sector funds: circulation % | 0.4 | 0.36 | reproduced |
| Select Sector funds: share % | 0.76 | 0.756 | reproduced |
| Select Sector funds: percentile bound % | 2.54 | 2.538 | reproduced |
| Select Sector funds: p (h=1) | 0.89 | 0.810 | reproduced |
| Select Sector funds: p (h=5) | 0.31 | 0.268 | partially reproduced |
| Select Sector funds: p, higher order joint | 0.96 | 0.969 | reproduced |
| Select Sector funds: moment admissible % | 0 | 0.0 | reproduced |
| US equity components: half mean speed % | 40.7 | 40.64 | reproduced |
| US equity components: speed dispersion % | 5.0 | 5.01 | reproduced |
| US equity components: circulation % | 0.1 | 0.07 | reproduced |
| US equity components: share % | 0.15 | 0.150 | reproduced |
| US equity components: percentile bound % | 0.92 | 0.932 | reproduced |
| US equity components: p (h=1) | 0.86 | 0.808 | reproduced |
| US equity components: p (h=5) | 0.55 | 0.451 | partially reproduced |
| US equity components: p, higher order joint | 0.98 | 0.981 | reproduced |
| US equity components: moment admissible % | 0 | 1.2 | not reproduced |
| International equity components: half mean speed % | 35.1 | 35.17 | reproduced |
| International equity components: speed dispersion % | 8.4 | 8.27 | reproduced |
| International equity components: circulation % | 0.4 | 0.40 | reproduced |
| International equity components: share % | 0.92 | 0.923 | reproduced |
| International equity components: inversion bound % | 1.40 | 1.300 | reproduced |
| International equity components: percentile bound % | 2.62 | 2.725 | reproduced |
| International equity components: p (h=1) | 0.29 | 0.241 | partially reproduced |
| International equity components: p (h=5) | 0.74 | 0.663 | partially reproduced |
| International equity components: p, higher order joint | 0.030 | 0.0280 | reproduced |
| International equity components: moment admissible % | 0 | 0.0 | reproduced |
| Fixed income components: half mean speed % | 30.7 | 30.64 | reproduced |
| Fixed income components: speed dispersion % | 11.3 | 11.33 | reproduced |
| Fixed income components: circulation % | 0.4 | 0.44 | reproduced |
| Fixed income components: share % | 1.03 | 1.037 | reproduced |
| Fixed income components: inversion bound % | 1.72 | 1.600 | reproduced |
| Fixed income components: percentile bound % | 2.57 | 2.560 | reproduced |
| Fixed income components: p (h=1) | 0.20 | 0.131 | partially reproduced |
| Fixed income components: p (h=5) | 0.57 | 0.502 | partially reproduced |
| Fixed income components: p, higher order joint | 0.013 | 0.0145 | partially reproduced |
| Fixed income components: moment admissible % | 15 | 13.8 | reproduced |
| Alternative and multi-asset components: half mean speed % | 47.3 | 47.32 | reproduced |
| Alternative and multi-asset components: speed dispersion % | 1.1 | 1.15 | reproduced |
| Alternative and multi-asset components: circulation % | 0.3 | 0.29 | reproduced |
| Alternative and multi-asset components: share % | 0.60 | 0.604 | reproduced |
| Alternative and multi-asset components: inversion bound % | 0.89 | 0.850 | reproduced |
| Alternative and multi-asset components: percentile bound % | 2.22 | 2.131 | reproduced |
| Alternative and multi-asset components: p (h=1) | 0.48 | 0.451 | reproduced |
| Alternative and multi-asset components: p (h=5) | 0.31 | 0.270 | partially reproduced |
| Alternative and multi-asset components: p, higher order joint | 0.13 | 0.126 | reproduced |
| Alternative and multi-asset components: moment admissible % | 0 | 0.0 | reproduced |
| Currency gaps: half mean speed % | 48.8 | 49.21 | reproduced |
| Currency gaps: speed dispersion % | 0.3 | 0.14 | not reproduced |
| Currency gaps: circulation % | 0.13 | 0.008 | not reproduced |
| Currency gaps: share % | 0.26 | 0.017 | not reproduced |
| Currency gaps: inversion bound % | 0.23 | none | not reproduced |
| Currency gaps: percentile bound % | 0.64 | 0.138 | not reproduced |
| Currency gaps: p (h=1) | 0.23 | 0.529 | not reproduced |
| Currency gaps: p (h=5) | 0.17 | 0.390 | not reproduced |
| Currency gaps: p, higher order joint | 0.088 | 1.0000 | not reproduced |
| Currency gaps: moment admissible % | 0 | 0.0 | reproduced |
| Currency gaps, limited: share % | 0.18 | 0.162 | reproduced |
| Currency gaps, limited: percentile bound % | 0.45 | 0.429 | reproduced |
| Currency gaps, limited: p (h=1) | 0.31 | 0.514 | not reproduced |
| Currency gaps, limited: p (h=5) | 0.096 | 0.2450 | not reproduced |
| Currency gaps, limited: p, higher order joint | 0.083 | 0.8360 | not reproduced |
| No direct test rejects at 5% (smallest p) | 0.05 | 0.131 | reproduced |
| Families with an admissible moment estimate | 0 | 0.0 | reproduced |

## Persistence of large displacements and convergence risk

Displacements beyond the 90th percentile of the estimation block, pooled over the funds of the
ex ante set, with intervals from resampling funds (Table 8). Files
`exp9_table8_displacements.csv`, `exp9_displacements.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Ex ante, h=1: realized | 0.52 | 0.527 | reproduced |
| Ex ante, h=1: interval low | 0.14 | 0.144 | reproduced |
| Ex ante, h=1: interval high | 0.76 | 0.781 | reproduced |
| Ex ante, h=1: state space | 0.43 | 0.438 | reproduced |
| Ex ante, h=1: AR(1) | 0.23 | 0.232 | reproduced |
| Ex ante, h=5: realized | 0.49 | 0.496 | reproduced |
| Ex ante, h=5: interval low | 0.12 | 0.107 | partially reproduced |
| Ex ante, h=5: interval high | 0.74 | 0.757 | reproduced |
| Ex ante, h=5: state space | 0.37 | 0.375 | reproduced |
| Ex ante, h=5: AR(1) | 0.01 | 0.013 | reproduced |
| Ex ante, h=10: realized | 0.50 | 0.507 | reproduced |
| Ex ante, h=10: interval low | 0.12 | 0.118 | reproduced |
| Ex ante, h=10: interval high | 0.77 | 0.770 | reproduced |
| Ex ante, h=10: state space | 0.32 | 0.321 | reproduced |
| Ex ante, h=10: AR(1) | 0.00 | 0.002 | reproduced |
| Ex ante, h=20: realized | 0.45 | 0.453 | reproduced |
| Ex ante, h=20: interval low | 0.06 | 0.060 | reproduced |
| Ex ante, h=20: interval high | 0.72 | 0.728 | reproduced |
| Ex ante, h=20: state space | 0.23 | 0.231 | reproduced |
| Ex ante, h=20: AR(1) | 0.00 | 0.000 | reproduced |
| h=5, realized minus AR(1): interval low | 0.10 | 0.094 | reproduced |
| h=5, realized minus AR(1): interval high | 0.72 | 0.738 | reproduced |
| h=5, realized minus state space: interval low | -0.30 | -0.305 | reproduced |
| h=5, realized minus state space: interval high | 0.48 | 0.486 | reproduced |
| Fixed income, h=1: realized | 0.91 | 0.914 | reproduced |
| Fixed income, h=1: state space | 0.65 | 0.652 | reproduced |
| Fixed income, h=1: AR(1) | 0.19 | 0.188 | reproduced |
| Fixed income, h=1: realized, evaluation block mean | 0.54 | 0.526 | reproduced |
| Fixed income, h=5: realized | 0.87 | 0.879 | reproduced |
| Fixed income, h=5: state space | 0.57 | 0.579 | reproduced |
| Fixed income, h=5: AR(1) | 0.01 | 0.010 | reproduced |
| Fixed income, h=5: realized, evaluation block mean | 0.47 | 0.415 | partially reproduced |
| Fixed income, h=10: realized | 0.87 | 0.877 | reproduced |
| Fixed income, h=10: state space | 0.50 | 0.507 | reproduced |
| Fixed income, h=10: AR(1) | 0.00 | 0.002 | reproduced |
| Fixed income, h=10: realized, evaluation block mean | 0.45 | 0.382 | partially reproduced |
| Fixed income, h=20: realized | 0.83 | 0.837 | reproduced |
| Fixed income, h=20: state space | 0.38 | 0.389 | reproduced |
| Fixed income, h=20: AR(1) | 0.00 | 0.000 | reproduced |
| Fixed income, h=20: realized, evaluation block mean | 0.34 | 0.308 | reproduced |
| US equity, h=1: realized | 0.12 | 0.125 | reproduced |

Realized persistence exceeds the AR(1) expectation from h=5 on. Measuring deviations from the
evaluation block mean lowers the realized fractions, consistent with level shifts between
blocks.

## Drifting or shifting means as alternatives to slow correction

Constant mean (M0), random walk mean (M1) and single break (M2) for the funds (Table S12,
Figure S3). Files `exp10_models.csv`, `exp10_forecasts.csv`, `exp10_likelihood_profile.csv`,
`exp10_bic_sensitivity.csv`
and `.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| LR rejections of M0 against M1 | 28 | 27.0 | reproduced |
| Funds with zero drift variance | 45 | 36.0 | partially reproduced |
| BIC prefers M0 | 91 | 83.0 | reproduced |
| BIC prefers M1 | 7 | 4.0 | partially reproduced |
| BIC prefers M2 | 17 | 29.0 | not reproduced |
| Median latent speed, M0 | 0.071 | 0.0582 | partially reproduced |
| Median latent speed, M1 | 0.090 | 0.0925 | reproduced |
| Median latent speed, M2 | 0.114 | 0.1141 | reproduced |
| Median half life, M0 (days) | 9.9 | 11.57 | partially reproduced |
| Median half life, M1 (days) | 7.4 | 7.24 | reproduced |
| Median transient share, M0 (%) | 97.9 | 98.58 | reproduced |
| Median transient share, M1 (%) | 97.3 | 97.89 | reproduced |
| Median transient share, M2 (%) | 97.2 | 97.18 | reproduced |
| Funds with negative phi under unconstrained M1 | 17 | 23.0 | partially reproduced |
| Ex ante, h=1: R2 of M0 (%) | 41.7 | 41.72 | reproduced |
| Ex ante, h=1: R2 of M1 (%) | 41.1 | 41.65 | reproduced |
| Ex ante, h=20: R2 of M0 (%) | 44.6 | 44.29 | reproduced |
| Ex ante, h=20: R2 of M1 (%) | 43.8 | 44.44 | reproduced |

The persistent component survives a moving mean: the median transient share stays above 97%
and latent correction stays far slower than apparent correction under all three descriptions.

## Currency parity gaps: transient decomposition, out of sample linear benchmark, and positive control with added noise

Gaps of 17 crosses against 10 dollar rates, 2003 to July 2023 (Table S11, Section 5.6), from
Massive and Yahoo Finance daily closes instead of Bloomberg. Files `exp11_*.csv`,
`exp11_currency_benchmark.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Days per cross (median) | 5293 | 5013.0 | reproduced |
| Median absolute gap (bp) | 0.5 | 1.53 | not reproduced |
| Smallest apparent speed | 0.91 | 0.976 | reproduced |
| Largest apparent speed | 1.01 | 1.010 | reproduced |
| Median apparent speed | 0.97 | 0.999 | reproduced |
| Predicted benchmark kappa/2, median (%) | 48.0 | 49.98 | reproduced |
| Realized R2_OS of the frozen linear forecast, median (%) | 48.8 | 49.91 | reproduced |
| Realized minus predicted, smallest | -0.027 | -0.3464 | not reproduced |
| Realized minus predicted, largest | 0.046 | 0.0941 | not reproduced |
| Rejections of no transient component (of 17) | 15 | 16.0 | reproduced |
| Rejections with an admissible persistent component | 15 | 16.0 | reproduced |
| Smallest transient share among those (%) | 99.9 | 99.93 | reproduced |
| Gaps with phi >= 0.99 | 12 | 14.0 | partially reproduced |
| KPSS rejections | 15 | 14.0 | reproduced |
| State space gain over linear, median (% of Q) | 0.4 | 0.47 | partially reproduced |
| State space gain over linear, largest (% of Q) | 3.2 | 28.45 | not reproduced |
| Clark-West rejections | 13 | 13.0 | reproduced |
| Positive control, currencies, variance x0.25: attributed | 0.98 | 1.001 | reproduced |
| Positive control, currencies, variance x1: attributed | 0.98 | 0.992 | reproduced |
| Positive control, funds, variance x0.25: attributed | 0.98 | 0.999 | reproduced |
| Positive control, funds, variance x1: attributed | 0.98 | 0.980 | reproduced |
| Funds: median change of latent coefficient (mean of both ratios) | 0.021 | 0.0186 | partially reproduced |

## Deviations from the paper

Data:
- **Currency closes.** The paper uses Bloomberg closing values. Here closes are Massive forex
  daily bars (through the QuantX Dataloader) from 2009-09-25, where Massive forex history
  starts, and Yahoo Finance before that date. Every currency series therefore mixes the two
  sources, and the sources do not share a closing time with Bloomberg. Series have different
  lengths (Yahoo starts later for some Australian dollar series), the median is 5013 days
  against 5293, and each gap's estimation block is the first half of its own days. The
  circulation analysis needs all 17 gaps on a day and has 4323 days.
- **Currency gap values.** The unclipped gaps have a median absolute value of about three times
  the paper's and a circulation share near zero. After clipping at ten robust standard
  deviations the circulation share and its percentile bound agree with the paper, which shows
  that extreme observations drive the unclipped circulation results. The p values of the direct
  tests still differ for the clipped gaps.
- **Fund classification.** The paper separates international from domestic equity by a rule on
  the fund name that it does not spell out; the name fragments used are in `src/config.py`.
  The international equity set counts differ by at most two funds from Table 5.

Choices where the paper does not specify a detail:
- Grid resolution of the nested search over (phi, a): a coarse grid followed by successive
  refinement.
- GARCH(1,1) coefficients of the simulated innovations: alpha 0.10, beta 0.85.
- Size and power designs: random walk innovation variance 0.001, AR coefficient 0.5 in the
  "random walk plus AR(1)" design, component variances 0.3 and 0.7 in the two component design.
  These were selected by comparing rejection rates with Table 2.
- Panels: the common shock carries half of the shock variance.
- Test of the restriction rho(2)/rho(1)=phi: the ratio form of the statistic. The difference
  form rho(2) - phi rho(1) rejects for a much larger share of funds; the choice between the
  two was made by comparison with the paper's 8%, so that row is not independent evidence.
- Large displacements: deviations are pooled in units of each fund's estimation block standard
  deviation, and the evaluation mean diagnostic selects the large dates again relative to the
  evaluation block mean and standard deviation. Both readings were adopted because they match
  Table 8; `exp9_table8_displacements.csv` also reports the variant that keeps the dates.
- Intervals of the differences between realized and expected fractions: the paper states only
  that intervals come from resampling funds. Drawing the funds independently for the two terms
  reproduces the reported [-0.30, 0.48]; drawing the same funds for both (the `_paired` columns)
  gives narrower intervals. The independent version is reported because it matches the paper,
  so these two rows are not independent evidence.
- Block lengths (20 days), numbers of replications for the direct test, the inversion grid and
  simulations, and the orientations of the antisymmetric coupling (random antisymmetric
  matrices of unit norm) are set in `src/config.py`.

Remaining material differences and their status:
- **Currency rows of Table 4 and Table S11** (median absolute gap, range of benchmark errors,
  largest state space gain, circulation shares and p values): the unclipped circulation shares
  are driven by extreme observations (see the clipped row). Restricting the sample to the days
  served by Massive alone (`exp11_summary.csv`, row "Massive history only") lowers the largest
  state space gain toward the paper's value but leaves it more than twice as large, while the
  median absolute gap stays well above 0.5 bp. The pre-2009 source is therefore not the whole
  explanation; the cause is not identified.
- **False discoveries in panels** (controlled systems): the paper reports none in all-null
  panels and 1.5% with 115 alternatives, and does not specify how much of each shock is common
  to the series. The table above uses a common share of one half, at which one of the 8 all-null
  panels has rejections. With a common share of one quarter and the same seeds
  (`exp2_panel_fdr_sensitivity.csv`) the all-null panels have no rejection, as in the paper,
  and with 115 alternatives the false discovery proportion is 0.82%. The all-null difference
  therefore depends on the common share; with 115 alternatives the proportion stays below the
  paper's at both shares and that cause is not identified.
- **D1 at T=5000, median transient share** and the D1 and D7 rejection rates: D1 has no
  transient component and its estimates sit on the boundary; the cause of the difference was
  not identified.
- **Drifting and shifting means**: fewer funds with zero drift variance and different BIC
  counts for M1 and M2, and a slower M0 latent speed than in Table S12. The M0 median here
  uses the exact diffuse likelihood for the mean; the sample mean estimator of the
  decomposition gives a median closer to the paper's (`exp4_table5_panel_b.csv`). The paper
  does not specify how many parameters the break adds in BIC. The count of funds preferring M2
  depends strongly on it (`exp10_bic_sensitivity.csv`): the paper's counts lie between the
  results for two and three added parameters. The table above uses two (second mean and break
  date).
- **Loss of the local level model** (Table 7): at twenty days the lower endpoint of the loss
  interval changes sign across bootstrap seeds (`exp7_interval_seed_sensitivity.csv`), so
  whether that loss is significant is not settled by 999 replications. At one day the interval
  excludes zero for every seed, as in the paper, but its lower endpoint stays above the paper's;
  the cause was not identified.
- **Funds with an estimated coefficient of at least 0.99** (Table 5 discussion): more funds than
  in the paper. A finer search over (phi, a) returns the same estimates, so the search does not
  explain it; the cause was not identified.
- **Linear benchmark for fixed income** (Table S2): the upper endpoint of the interval of the
  median difference is just below zero and the paper's just above it; the cause was not
  identified.
- **Small values**: the coverage for D5 at 483 observations is a few percent against zero, and
  the moment estimator is admissible in a small share of replications for the US equity
  components against zero. The causes were not identified.

## Not reproduced

- Figure 1 (schematic of the mechanisms) and Figure S1 (SPY premium series).
- Table S1 (correction speed and forecasts for SPY alone).
- Table S6, Panel A (rejection rates of the circulation test in simulated autoregressions);
  its Panel B design is covered in part by the power study in `exp8_power.csv`.
