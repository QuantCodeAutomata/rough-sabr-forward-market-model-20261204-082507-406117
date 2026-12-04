# Results — Rough SABR Forward Market Model (Adachi and Fukasawa, arXiv:2509.25975)

Replication of Sections 6.1–6.3 and Appendix B on USD SOFR swaption smiles of 9 December 2024.
All numbers below are read from the files in `results/` written by the final runs
(`comparison_summary.csv` and `exp3_vs_paper.csv` come from `python -m exp.compare_with_paper`).
Verdict rule per metric: *reproduced* = same sign and within 10% of the paper value; *not reproduced* = opposite sign or
more than 50% away; *partially reproduced* otherwise. Cell counts are in `comparison_summary.csv`.

**Headline.** The inputs differ materially from the paper's (see Deviations: Treasury-based curve, smiles read off the paper's figures),
and the quantitative values of Tables 2–8 are therefore only partly reproduced. Qualitative findings that hold:
kappa across expiries narrows as H falls (Table 2), the Hagan formula departs from Monte Carlo at long maturities, the mapped swap
model fits the 1Y-tenor smiles better than the full FMM, and the rough SABR formula is a poor pricing engine (Appendix B). Findings that do **not** hold:
the first-step RMSE is not minimised at H = 0.2 (it is minimised at H = 0.5), and H = 0.2 has the lower RMSE than H = 0.5 only in 4 of 11 (FMM) / 3 of 11 (mapped SMM) pairs.

## Separate-tenor calibration of the rough Bergomi forward swap model (Section 6.1, Table 2)

Files: `exp1_table2_kappa.csv`, `exp1_table2_paper.csv`, `exp1_kappa_range.csv`, `exp1_hagan.csv`, `exp1_calibration_details.csv`, `exp1_s0_sensitivity.csv`.
Setup: kappa and the smile correlation fitted per smile and per fixed H; v(0) matched to the ATM implied volatility; 1,000,000-path final pricing,
100,000 paths inside the optimiser, 200 time steps, hybrid scheme with Black–Scholes control variate. Hagan row reported as 2·nu (nu = SABR vol-of-vol), since (23) gives d√V = (kappa/2)√V dW.

| row | 1Y | 3Y | 5Y | 10Y | paper 1Y / 3Y / 5Y / 10Y |
|---|---|---|---|---|---|
| Hagan (2nu) | 1.925 | 1.522 | 1.225 | 0.766 | 1.743 / 1.095 / 1.001 / 0.842 |
| H=0.5 | 2.256 | 2.758 | 6.000 (bound) | 1.332 | 1.952 / 1.328 / 1.415 / 3.525 |
| H=0.2 | 1.366 | 1.799 | 1.720 | 1.195 | 1.201 / 1.091 / 1.241 / 1.473 |
| H=0.05 | 0.807 | 1.128 | 0.969 | 0.791 | 0.782 / 0.835 / 0.944 / 0.762 |

Cross-expiry range of kappa (`exp1_kappa_range.csv`): H = 0.5: [1.332, 6.000] (width 4.67; the 5Y value sits on the upper search bound 6);
H = 0.2: [1.195, 1.799] (width 0.60); H = 0.05: [0.791, 1.128] (width 0.34). Paper: roughly [1.33, 3.53] at H = 0.5 and [1.09, 1.47] at H = 0.2.

* Of the 44 cells with a paper value, 5 are reproduced, 25 partially and 14 not (median relative difference 0.28) — **partially reproduced**.
* Range narrows for H < 0.5 (width falls monotonically from 4.67 to 0.34): **reproduced** (qualitative).
* Hagan row vs Monte Carlo H = 0.5: the two disagree increasingly with maturity (1Y 1.93 vs 2.26, 3Y 1.52 vs 2.76, 5Y 1.22 vs 6.00), as in the paper (3Y–10Y): **reproduced** (qualitative); at 10Y the Monte Carlo value exceeds the Hagan value (1.33 vs 0.77) as in the paper (3.53 vs 0.84).
* Absolute Hagan values: 1Y within 10% (1.925 vs 1.743 is +10.4%, i.e. partially), 3Y/5Y/10Y +39%/+22%/−9%: **partially reproduced**.
* `exp1_s0_sensitivity.csv`: the Hagan 2nu at 1Y moves from 1.28 to 2.52 when the forward swap rate is shifted by −1% … +1%; the level of the curve is a first-order driver of kappa (Deviations).

## First-step joint calibration (Section 6.2 step 1, Table 3)

Files: `exp2_table3.csv`, `exp2_table3_paper.csv`, `exp2_alpha_rho_all_nodes.csv`, `exp2_par_shift_sensitivity.csv`.
Setup: kappa and rho_{0,i} at nodes 2, 4, 6, 11 (linear interpolation, flat extrapolation), alpha_i solved by ATM matching for i = 11 … 2, 100,000 paths inside the optimiser, 1,000,000 paths for the reported implied vols.

| H | kappa (paper) | RMSE % (paper) | alpha_2, alpha_4, alpha_6, alpha_11 | rho_{0,2}, rho_{0,4}, rho_{0,6}, rho_{0,11} |
|---|---|---|---|---|
| 0.5 | 2.243 (1.721) | 0.738 (0.728) | 0.321, 0.300, 0.384, 0.597 (0.315, 0.315, 0.343, 0.401) | −66.1, −44.3, −53.6, −58.6 % (−63.9, −39.8, −46.7, −47.0) |
| 0.2 | 1.463 (1.177) | 0.941 (0.505) | 0.286, 0.242, 0.264, 0.295 (0.288, 0.271, 0.268, 0.251) | −67.3, −49.1, −61.0, −65.8 % (−61.5, −43.8, −53.2, −55.3) |
| 0.05 | 0.872 (0.818) | 1.433 (0.707) | 0.180, 0.156, 0.160, 0.158 (0.186, 0.173, 0.169, 0.154) | −99.5, −90.3, −99.5, −99.5 % (−97.1, −74.2, −94.2, −99.8) |

* kappa (10 cells): 1 reproduced, 9 partially; the decrease of kappa with H is reproduced: **partially reproduced**.
* alpha_2 (3 of 3 reproduced), alpha_4 (2 of 3), alpha_6 (2 of 3), alpha_11 (1 of 3): **partially reproduced** (alpha_11 at H = 0.5 is 49% above the paper).
* rho_{0,i}: **partially reproduced** (signs and magnitudes agree; rho_{0,4}, rho_{0,6}, rho_{0,11} 12–19% median deviation).
* RMSE: H = 0.5 is within 1.3% of the paper (0.738 vs 0.728); H = 0.2 and H = 0.05 are 86% / 103% above. The RMSE-minimising Hurst exponent is **H = 0.5** in our run (RMSE rises monotonically as H falls: 0.738 → 0.941 → 1.433), whereas the paper finds H = 0.2 (0.505%): **not reproduced**.
* Sensitivity (`exp2_par_shift_sensitivity.csv`, par yields shifted by −0.5%, 100,000 paths): kappa = 1.764 / 1.198 / 0.976 and RMSE = 0.762 / 0.879 / 1.024 % at H = 0.5 / 0.2 / 0.1. kappa moves close to the paper (1.721 / 1.177 / 0.982) while RMSE still increases as H falls, so the curve level explains the kappa gap but not the RMSE ordering.

## Second-step correlation calibration (Section 6.2 step 2, Tables 4–5)

Files: `exp3_corr_H0.5.csv`, `exp3_corr_H0.2.csv`, `exp3_omega_H*.csv`, `exp3_row_rmse_H*.csv`, `exp3_summary.csv`, `exp3_vs_paper.csv`.
The matrices are indexed 2…11 (10 × 10, as in the paper's tables). Row-wise angle calibration on co-terminal ATM swaptions with 50,000 paths inside the optimiser.

* H = 0.5 vs Table 4 (45 off-diagonal entries): mean 0.518 (paper 0.593), mean absolute difference 0.148, correlation between the two sets of entries 0.89; maturity decay of the correlations present (first row 1.00, 0.91, 0.90, 0.87, 0.65, 0.38, 0.14, −0.05, −0.04, −0.03 against the paper's 1.00 … 0.42): **partially reproduced**.
* H = 0.2 vs Table 5 first row: our mean 0.967, paper 0.777, mean absolute difference 0.189: **not reproduced** — the estimated correlations are close to 1 almost everywhere (mean off-diagonal 0.948, `exp3_summary.csv`), higher than the paper's.
* Qualitative claims: correlations decay with maturity distance (holds at H = 0.5, almost absent at H = 0.2 where all entries are near 1); matrix higher at H = 0.2 than at H = 0.5 (0.948 vs 0.518): **reproduced** direction, with a larger magnitude than in the paper.
* The cause of the near-unit correlations at H = 0.2 was not identified.

## Validation of the calibrated FMM and the mapped swap model (Section 6.3, Table 6, Figures 1–4)

Files: `exp4_table6_model.csv`, `exp4_table6_paper.csv`, `exp4_h02_better_counts.csv`, `exp4_smiles_H0.5.png`, `exp4_smiles_H0.2.png`.
FMM simulated under the T_N-forward measure with the Appendix A drifts; FMM and mapped SMM both with 200,000 paths (FMM with a regression control variate on the zero-coupon-bond martingales, mapped SMM with the Black–Scholes control variate).
The figures show implied volatilities against strike with ±2 standard error bars.

Table 6 RMSE (vol points), ours (paper): FMM H = 0.5 / H = 0.2 / mapped SMM H = 0.5 / H = 0.2.

| pair | FMM 0.5 | FMM 0.2 | SMM 0.5 | SMM 0.2 |
|---|---|---|---|---|
| 1Yx1Y | 1.63 (1.42) | 1.37 (1.03) | 1.10 (0.87) | 1.26 (0.61) |
| 10Yx1Y | 0.39 (0.34) | 0.55 (0.54) | 0.37 (0.28) | 0.40 (0.49) |
| 1Yx10Y | 4.68 (2.27) | 3.78 (2.26) | 4.84 (2.29) | 4.20 (2.40) |
| 5Yx5Y | 1.63 (1.25) | 1.18 (0.82) | 1.99 (1.15) | 1.60 (0.71) |

(all eleven pairs are in the CSV). Of the 44 cells, 2 are reproduced, 15 partially and 27 not (median relative difference 0.69): **not reproduced** quantitatively.

* H = 0.2 beats H = 0.5 in 4 of 11 pairs under the FMM and 3 of 11 under the mapped SMM (paper: most pairs): **not reproduced**.
* In-sample 1Y-tenor pairs: the mapped SMM fits the market better than the FMM at H = 0.5 (SMM RMSE below FMM RMSE for all four pairs: 1.10 vs 1.63, 0.67 vs 2.64, 0.57 vs 2.08, 0.37 vs 0.39), and the FMM fit is almost perfect only for 10Yx1Y (0.39), as the paper states: **reproduced** (qualitative). The FMM-minus-SMM discrepancy is, however, large for expiries of 3Y and 5Y (largest absolute implied-vol difference within a smile up to 2.56 vol points for 3Yx1Y at H = 0.5, `exp4_table6_model.csv`), whereas the paper finds FMM and mapped SMM close; the FMM RMSE of 2.1–3.6 points for the 3Y and 5Y expiries is well above the paper's 0.98–1.50: the closeness of FMM and mapped SMM out of sample is **not reproduced**; the cause was not identified.
* Failure mode at 1Yx5Y and 1Yx10Y: both pairs have large RMSE (1Yx5Y 2.27–3.19, 1Yx10Y 3.78–4.84 points across the four columns; 1Yx10Y is the largest in every column), as in the paper (which reports 1.18–1.56 and 2.26–2.40); the steepness of the model smile relative to the market was not tested separately: **partially reproduced**.

## Rough SABR formula as pricing engine (Appendix B, Tables 7–10, Figures 5–8)

Files: `exp5_table7_kappa.csv`, `exp5_table7_paper.csv`, `exp5_table7_details.csv`, `exp5_table8.csv`, `exp5_table8_paper.csv`, `exp5_alpha_rho_all_nodes.csv`, `exp5_corr_H0.5.csv`, `exp5_corr_H0.15.csv`, `exp5_omega_H*.csv`, `exp5_validation_rmse.csv`, `exp5_smiles_H0.5.png`, `exp5_smiles_H0.15.png`.
Formula of Fukasawa and Gatheral (2022), coded from the paper's expansion; calibration drivers identical to the Monte Carlo ones.

* Table 7 (kappa, formula): 40 cells compared, 11 reproduced, 29 partially, 0 not reproduced (median relative difference 0.23): **partially reproduced**. Row H = 0.5: 1.895 / 1.613 / 1.230 / 0.672 (paper 1.730 / 1.102 / 0.994 / 0.851), close to the Hagan row as in the paper. The cross-expiry range narrows as H falls (H = 0.5: [0.672, 1.895]; H = 0.05: [0.802, 1.140]), with the 1Y entry decreasing from 1.895 to 0.802 and the 10Y entry increasing from 0.672 to 0.811 (paper: 1.730 to 0.731 and 0.851 to 0.740).
* Table 8 (first step, formula; paper rows H = 0.5, 0.15, 0.05 compared): kappa at H = 0.5 is 1.428 (paper 1.184) and **falls** as H decreases (0.889 at H = 0.05), whereas the paper reports kappa rising to 1.682 at H = 0.15 and 2.410 at H = 0.05: **not reproduced**. RMSE: 1.751 / 0.951 / 1.142 % at H = 0.5 / 0.15 / 0.05 (paper 1.339 / 0.305 / 0.464 %); the minimum is at H = 0.2 (0.916 %), the same direction as the paper's improvement with smaller H but a factor of about 3 above the paper's best: **partially reproduced** for the H-dependence, **not reproduced** in level. alpha_i decrease with H in the paper; ours are 0.28 → 0.13 (alpha_2) as H goes 0.5 → 0.05, the same direction; their levels differ (alpha_11 0.048 vs paper 0.082 at H = 0.5).
* Tables 9–10 (formula-based correlations at H = 0.5 and 0.15; paper entries not tabulated in the repository): our matrices are saved in `exp5_corr_H*.csv`; the mean off-diagonal correlation is 0.975 at H = 0.5 and 0.998 at H = 0.15, higher than the Monte Carlo-based 0.518 (H = 0.5) and 0.948 (H = 0.2), the direction the paper reports. Entry-by-entry comparison with the paper's Tables 9–10 was not done.
* Figures 5–8 analogue (`exp5_validation_rmse.csv`): with formula-calibrated parameters, the formula-priced mapped SMM fits the 1Y-tenor smiles much better (RMSE 0.85–2.4 points at H = 0.5, 0.56–1.2 at H = 0.15) than the Monte Carlo prices of the FMM (6.8–19.4 points at H = 0.5; 7.4–10.8 at H = 0.15) and of the mapped SMM (6.7–19.4 and 7.0–10.8), and the formula deviates from Monte Carlo by up to 24.7 vol points. The conclusion that the formula is not accurate enough for this purpose: **reproduced**.

## Deviations from the paper

* **Rate and swaption data.** The paper uses Bloomberg SOFR swap and swaption data. Neither is served by the QuantX Dataloader or by Massive (only the Treasury-yield and funding-conditions endpoints are available; futures are not entitled). The discount curve is bootstrapped from the 9 December 2024 Treasury par-yield curve (Massive `/fed/v1/treasury-yields`) together with overnight SOFR (`/fed/v1/funding-conditions`), not from a SOFR swap curve. The forward swap rates S_0 differ from the paper's accordingly; shifting the par yields by −0.5% moves kappa (H = 0.5, 0.2, 0.1) to 1.764 / 1.198 / 0.976, close to the paper's 1.721 / 1.177 / 0.982, and the Hagan row (2nu) by 0.13–0.32 per 0.5% shift in S_0, depending on the expiry (`exp1_s0_sensitivity.csv`). The unshifted curve is used for all main results. This is an identified driver of the kappa levels but not of the RMSE ordering (see Table 3).
* **Market smiles.** The swaption implied volatilities are the integer-percent "Market" columns of the paper's Figures 2 and 4 (the paper's own published data), at the strikes printed there; they are rounded to 0.5–1 vol point, which sets a floor on achievable RMSE and bears on the RMSE values of Tables 3, 6, 8. The 1Y-tenor smiles are placed on a uniform grid ATM + {−2%, −1.5%, …, +2%}, matching the nine printed strikes of Figure 2, rather than the non-uniform offsets listed in Section 6.1 (the strike grid of the paper's Section 6.1 and that of its figure tables differ; the figure-table grid was adopted). Tenors ≥ 2Y use the five printed strikes of Figure 4, offsets −2%, −1%, 0, +1%, +2%. The ATM quotes of all other maturity/tenor pairs needed by the ATM-matching step are obtained by linear interpolation (nearest quote outside the convex hull) of the ATM quotes of the printed smiles; the paper's full ATM surface is not available.
* **Monte Carlo configuration.** Paper: 1,000,000 paths inside the optimisers and for all pricing. Executed: 100,000 paths inside the optimisers of exp1 and exp2 (1,000,000 paths for the final reported implied volatilities of those two experiments), 50,000 paths in the second-step angle optimisation (exp3), and 200,000 paths for both the FMM and the mapped swap model in the validation (exp4) and in the Monte Carlo curves of exp5 (the formula-based calibrations of exp5 use no Monte Carlo). The first-step grid takes about 50 minutes at 100,000 paths and scales linearly in the path count, so the paper configuration (about 8 hours for the first step alone) exceeded the replication's time limit. The paper configuration is selectable with `--full` (e.g. `python -m exp.exp2_first_step --full`). No run at the paper's path count was made, so the reduced path count is not claimed as a cause of any gap.
* **Time grid and scheme.** 200 time steps (the paper's main setting; its refinement to 1000 steps was not run). The Volterra integral is simulated with unit-step hybrid-scheme weights (exact cell integrals of the power kernel) plus an independent Gaussian residual for the last cell (cutoff and power-series order are not specified in the paper). Control variate: Black–Scholes paths with the ATM volatility.
* **Parameters not given in the paper.** Optimisers are `scipy.optimize.least_squares`/bounded searches with kappa ∈ [0.05, 6] and rho ∈ [−0.99, 0] (rho for the separate-tenor smiles; node correlations within [−0.995, 0]); starting values, seeds (common random numbers, seed 12345) and tolerances are our choices. The kappa of the H = 0.5 5Y smile lies on the upper bound 6.
* **Hagan row.** Reported as 2·nu with the lognormal SABR (beta = 1) formula of Hagan et al. (2002); the paper does not state how its first row maps to the model's kappa, and (23) implies a SABR vol-of-vol of kappa/2.
* **Rough SABR formula.** Implemented directly from Fukasawa and Gatheral (2022); no reference implementation was available for comparison.
* **FMM simulation.** The FMM is simulated under the T_N-forward measure with log-Euler steps and a regression control variate on the zero-coupon bond ratios; the paper does not state its working measure or scheme.
* **Authors' code.** The paper links no code or data; none was used.

## Not reproduced

* The RMSE-minimising Hurst exponent H = 0.2 (Table 3, RMSE 0.505%): our first-step RMSE is minimal at H = 0.5; the cause was not identified (only the curve level was shown to affect kappa).
* Table 5 beyond its first row, and Tables 9–10 entry by entry: the paper's entries were not compared (only the first row of Table 5 and Table 4 are compared); the H = 0.2 correlation level is not reproduced (see above).
* The 1000-step refinement and the additional market dates (Appendices D and E) are out of the selected scope and were not run.
* Table 6 and Figures 1–4: the pair-wise RMSE magnitudes and the H = 0.2 > H = 0.5 ranking are not reproduced (see above).
