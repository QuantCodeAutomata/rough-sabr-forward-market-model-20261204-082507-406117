# AGENTS.md

Replication of "Rough SABR Forward Market Model" (Adachi and Fukasawa, arXiv:2509.25975): rough Bergomi forward swap model calibration, two-step calibration of the rough SABR forward market model (FMM), validation against swaption smiles of 9 December 2024, and the rough SABR formula (Fukasawa–Gatheral) as a pricing engine.

## Layout
- `src/` flat library modules: `config.py` (all parameters, paper value and executed value side by side), `curve.py`, `black.py`, `model.py` (xi curves, mapping to model (23)), `rough_mc.py` (hybrid-scheme Monte Carlo with Black–Scholes control variate), `fmm.py` (full FMM Monte Carlo), `rough_sabr_formula.py`, `engines.py` (interchangeable Monte Carlo / formula pricing), `separate_tenor.py`, `first_step.py`, `second_step.py`, `calibration.py`, `market.py`, `paper_values.py` (values reported in the paper).
- `exp/` experiment scripts (`exp1_separate_tenor`, `exp2_first_step`, `exp3_second_step`, `exp4_validation`, `exp5_formula`, sensitivity scripts, `compare_with_paper`).
- `data/data_loader.py` the only data-loading code (Treasury par yields and SOFR from Massive REST; swaption smiles are the market values printed in the paper).
- `tests/` pytest files; `results/` aggregate tables, static plots and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; copy `.env.example` to `.env` and fill in the keys (never commit `.env`).
- Tests: `python -m pytest -m "not market_data"` (synthetic inputs); `python -m pytest -m market_data` needs `MASSIVE_API_KEY`.
- Experiments (from the repository root): `python -m exp.exp1_separate_tenor`, `exp2_first_step`, `exp3_second_step`, `exp4_validation`, `exp5_formula`, then `python -m exp.compare_with_paper`.
- Full paper configuration (1,000,000 paths inside the optimisers): add `--full`, e.g. `python -m exp.exp2_first_step --full` (several hours).
- `reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; no sys.path edits.
- API keys only in the uncommitted `.env`; no market-data time series, caches or `.html` files in the repository.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
