# Rough SABR Forward Market Model — replication

**Paper:** *Rough SABR Forward Market Model*, Adachi and Fukasawa (arXiv:2509.25975).
The paper proposes a forward market model for forward term rates with rough SABR-type stochastic volatility,
maps swaptions to a rough Bergomi forward swap model, and calibrates it to USD SOFR swaption smiles of 9 December 2024.

## Experiments

| Module | Paper | Content |
|---|---|---|
| `exp.exp1_separate_tenor` | Section 6.1, Table 2 | separate calibration of kappa for the four 1Y-tenor smiles, H = 0.5 … 0.05, plus the Hagan lognormal-SABR row |
| `exp.exp1_s0_sensitivity` | Section 6.1, Table 2 (first row) | sensitivity of the Hagan vol-of-vol row to the level of the forward swap rate |
| `exp.exp2_first_step` | Section 6.2 step 1, Table 3 | joint calibration of kappa and rho_{0,i} (nodes 2, 4, 6, 11), ATM-matched alpha_i, RMSE per H |
| `exp.exp3_second_step` | Section 6.2 step 2, Tables 4–5 | angle-parametrised correlation matrix from co-terminal ATM swaptions, H = 0.5 and 0.2 |
| `exp.exp4_validation` | Section 6.3, Table 6, Figures 1–4 | FMM and mapped-SMM implied vols versus market smiles, per-pair RMSE |
| `exp.exp5_formula` | Appendix B, Tables 7–10, Figures 5–8 | all stages repeated with the rough SABR formula (Fukasawa–Gatheral) as pricing engine |

Layout: `src/` (model, Monte Carlo engine, curve, calibration, rough SABR formula; all parameters in `src/config.py`),
`exp/` (experiment scripts), `data/data_loader.py` (market inputs), `tests/`, `results/` (aggregate tables, static plots, `RESULTS.md`).

## Setup and usage

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in the keys; only MASSIVE_API_KEY is used by the loader
python -m pytest -m "not market_data"     # unit tests on synthetic inputs
python -m pytest -m market_data            # needs MASSIVE_API_KEY
python -m exp.exp1_separate_tenor          # writes results/exp1_*.csv
python -m exp.exp2_first_step              # results/exp2_*.csv   (about 50 minutes)
python -m exp.exp3_second_step             # results/exp3_*.csv
python -m exp.exp4_validation              # results/exp4_*.csv/.png
python -m exp.exp5_formula                 # results/exp5_*.csv/.png
bash reproduce.sh                          # everything above
```

Each experiment accepts `--full`, which uses the paper's 1,000,000 paths inside the optimisers
(`N_PATHS_CAL_PAPER`, `EXP4_FMM_PATHS_PAPER` in `src/config.py`); the default runs use 50,000–200,000 paths inside the
optimisers (the first-step grid takes about 50 minutes at 100,000 paths and scales linearly with the path count) and 1,000,000 paths for the
final pricing of the reported implied volatilities of the mapped model (the FMM validation uses 200,000 paths).

## Data

Rates: overnight SOFR and the Treasury par-yield curve of 9 December 2024 from the Massive REST API (`/fed/v1`).
The market swaption smiles are the market implied volatilities printed in the paper's Figures 2 and 4.
See `results/RESULTS.md` ("Deviations from the paper") for the consequences.
Results and verdicts are in `results/RESULTS.md`.
