#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1_recovery
python -m exp.exp2_calibration
python -m exp.exp3_attenuation
python -m exp.exp4_decomposition
python -m exp.exp5_economics
python -m exp.exp6_horizons
python -m exp.exp7_forecasts
python -m exp.exp8_circulation
python -m exp.exp9_displacements
python -m exp.exp10_drifting_means
python -m exp.exp11_currency
