# Apparent predictability and hidden dynamics of imperfectly observed valuation gaps

Replication of the experiments of Alejandro Rodríguez Domínguez and Miquel Noguer i Alonso,
"Apparent predictability and hidden dynamics of imperfectly observed valuation gaps",
arXiv:2612.46849v1 [q-fin.PM], 2026.

A valuation gap observed with transient noise looks far more predictable than the persistent
component underneath it. The repository implements the persistent-plus-white-noise state space
model, the boundary test for a transient component, the circulation analysis of several gaps and
the out of sample checks, and compares each result with the paper in
[`results/RESULTS.md`](results/RESULTS.md).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add the two API keys
```

The keys are needed for the currency gaps (exp8 and exp11) and the market data tests. The fund
panel comes from the public archive `daggerok/SPDR`, cloned at the commit the paper names into a
directory outside the repository. Nothing downloaded is stored in the repository.

## Tests

```bash
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # without downloads
```

## Experiments

Run from the repository root. Each command writes aggregate tables and figures to `results/`.
All use the paper's simulation and resampling counts. Times are approximate, on 4 CPUs.

| Command | Content | Paper | Time |
|---|---|---|---|
| `python -m exp.exp1_recovery` | Recovery of components in controlled systems | Table 1, S8 | 10 min |
| `python -m exp.exp2_calibration` | Size and power of the test | Table 2, S13-S15 | 26 min |
| `python -m exp.exp3_attenuation` | Attenuation of circulation | Table 3, S9, S10 | 3 min |
| `python -m exp.exp4_decomposition` | Decomposition of ETF premiums | Table 5, S4, S5 | 15 min |
| `python -m exp.exp5_economics` | Creations, NAV asynchrony, characteristics | Table 6 | < 1 min |
| `python -m exp.exp6_horizons` | Horizon profile of autocorrelations | Figure 4 | < 1 min |
| `python -m exp.exp7_forecasts` | Frozen forecast comparison | Table 7, S2, S3 | < 1 min |
| `python -m exp.exp8_circulation` | Circulation in families of gaps | Table 4, S16-S18 | 23 min |
| `python -m exp.exp9_displacements` | Persistence of large displacements | Table 8 | < 1 min |
| `python -m exp.exp10_drifting_means` | Drifting or shifting means | Table S12, Figure S3 | 1 min |
| `python -m exp.exp11_currency` | Currency parity gaps | Table S11 | 3 min |

`bash reproduce.sh` runs the tests and then all experiments.

## Layout

- `src/` model, tests, resampling and evaluation code; parameters in `src/config.py`
- `data/` market data loading (`data_loader.py`) and synthetic designs (`generate_synthetic.py`)
- `exp/` one script per experiment
- `tests/` unit and market data tests
- `results/` aggregate tables, figures and the comparison with the paper
