# Guide for coding agents and contributors

Replication of Rodríguez Domínguez and Noguer i Alonso, "Apparent predictability and hidden
dynamics of imperfectly observed valuation gaps", arXiv:2612.46849v1 (2026).

## Layout

- `src/statespace.py`: persistent-plus-white-noise estimator (grid search, concentrated scale)
- `src/inference.py`, `src/funds.py`, `src/uncertainty.py`: boundary test, fund level selection,
  panel resampling
- `src/circulation.py`, `src/attenuation.py`, `src/families.py`: circulation of several gaps
- `src/forecasting.py`, `src/persistence.py`, `src/economics.py`, `src/drift.py`,
  `src/currency.py`, `src/specifications.py`, `src/recovery.py`: individual analyses
- `src/resampling.py`, `src/parallel.py`, `src/reporting.py`: shared utilities
- `data/`, `exp/`, `tests/`, `results/`: data code, experiment scripts, tests, outputs

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
python -m exp.exp1_recovery            # likewise exp2_calibration ... exp11_currency
bash reproduce.sh                      # tests and every experiment
```

Each experiment command runs the full configuration of the paper.

## Conventions

- Parameters only in `src/config.py`, each with its source.
- Data only through `data/`. Downloaded data and series derived from it are never committed;
  caches live outside the tracked tree.
- Unit tests use synthetic inputs. Tests on market data carry `@pytest.mark.market_data`, load a
  small slice once per session and are skipped without API keys.
- API keys only in an uncommitted `.env`.
- A rerun overwrites the files in `results/`. The numbers and verdicts in `results/RESULTS.md`
  must then be checked against the new files and updated by hand.
