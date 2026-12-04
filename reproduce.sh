#!/usr/bin/env bash
# Runs the tests and every experiment (reduced optimizer path counts; add --full for the paper's 1,000,000 paths inside the optimizers).
set -e
python -m pytest -m "not market_data"
python -m pytest -m market_data
python -m exp.exp1_separate_tenor
python -m exp.exp1_s0_sensitivity
python -m exp.exp2_par_shift_sensitivity
python -m exp.exp2_first_step
python -m exp.exp3_second_step
python -m exp.exp4_validation
python -m exp.exp5_formula
python -m exp.compare_with_paper
