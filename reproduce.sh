#!/usr/bin/env bash
# Runs the tests and all seven experiments; outputs overwrite the files in results/.
set -e
python -m pytest -q
python -m exp.exp1_equilibrium
python -m exp.exp2_depth
python -m exp.exp3_uncertainty
python -m exp.exp4_intensity
python -m exp.exp5_profit
python -m exp.exp6_elasticity
python -m exp.exp7_coercivity
python -m exp.summarize_comparisons
