"""All experiment parameters. Each variable: meaning, unit, source."""

# ---------------------------------------------------------------- common
N_TENORS = 11                 # N: last tenor index, T_N = 11 years (Section 6.2)
THETA = 1.0                   # year fraction theta_j = T_j - T_{j-1}, years (Section 6.1, annual legs)
H_GRID = [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]  # fixed Hurst exponents (Section 6.1/6.2)
SMILE_EXPIRIES = [1, 3, 5, 10]            # option expiries T_I of the 1Y-tenor smiles, years (Section 6.1)
SMILE_NODES = [2, 4, 6, 11]               # J = I + 1 for the smiles; nodes of rho_{0,i} (Section 6.2)
N_STEPS = 200                 # Monte Carlo time steps per path (paper's main calibration, Appendix D)
N_STEPS_ROBUST = 1000         # refined time grid of the paper's robustness check (Appendix D)
N_PATHS_PAPER = 1_000_000     # Monte Carlo paths of the paper (Section 6.1)
N_PATHS_RUN = 1_000_000       # paths used for the final pricing of reported implied vols
N_PATHS_CAL_PAPER = 1_000_000 # paths used inside the optimizer in the paper (Section 6.1)
N_PATHS_CAL_RUN = 100_000     # paths used inside the optimizer in the executed runs (time limit)
MC_SEED = 12345               # seed of the common random numbers; not specified in the paper
N_STD_ERRBAR = 2.0            # width of the Monte Carlo error bars, standard deviations (Section 6.3)
IV_FLOOR = 1e-4               # lower bound of the Black implied volatility search, decimal
IV_CAP = 5.0                  # upper bound of the Black implied volatility search, decimal

PAR_YIELD_SHIFT = 0.0         # parallel shift added to the Treasury par yields before bootstrapping, decimal; 0 = unshifted (swap curve not available)
PAR_YIELD_SHIFT_SENSITIVITY = -0.005  # shift of the par yields in the curve-level sensitivity run of exp_2, decimal; not specified in the paper (swap curve unavailable)

# ---------------------------------------------------------------- exp_1 (Section 6.1, Table 2)
EXP1_KAPPA_BOUNDS = (0.05, 6.0)   # search bounds for kappa; not specified in the paper
EXP1_RHO_BOUNDS = (-0.99, 0.0)    # bounds for the smile correlation rho of (23); not specified in the paper
EXP1_FREE_RHO = True              # rho is calibrated per smile together with kappa (not specified in the paper)

# ---------------------------------------------------------------- exp_2 (Section 6.2, step 1, Table 3)
EXP2_KAPPA_BOUNDS = (0.05, 6.0)   # bounds for the common kappa; not specified in the paper
EXP2_RHO_BOUNDS = (-0.995, 0.0)   # bounds for the node correlations rho_{0,i}; not specified in the paper
EXP2_KAPPA_START = 1.5            # optimizer starting value of kappa; not specified in the paper
EXP2_RHO_START = -0.5             # optimizer starting value of rho_{0,i}; not specified in the paper
EXP2_ALPHA_TOL = 1e-6             # tolerance on the ATM implied vol when solving the variance level, decimal; not in the paper

# ---------------------------------------------------------------- exp_3 (Section 6.2, step 2, Tables 4-5)
EXP3_H_VALUES = [0.5, 0.2]       # Hurst exponents of the second step (Section 6.2)
EXP3_ANGLE_START = 1.0           # optimizer starting value of every free angle, rad; not specified in the paper
EXP3_ANGLE_BOUNDS = (0.0, 3.141592653589793)  # bounds of the angles, rad (Rapisarda et al. 2007 parametrization)
EXP3_PATHS_CAL = 50_000          # paths used inside the angle optimizer (time limit; paper: 1,000,000)

# ---------------------------------------------------------------- exp_4 (Section 6.3, Table 6)
EXP4_H_VALUES = [0.5, 0.2]       # Hurst exponents compared in Table 6 (Section 6.3)
EXP4_FMM_PATHS = 200_000         # paths of the full FMM Monte Carlo (paper: 1,000,000)

# ---------------------------------------------------------------- exp_5 (Appendix B, Tables 7-10)
EXP5_H_VALUES_STEP2 = [0.5, 0.15]  # Hurst exponents of Tables 9-10 (Appendix B)
EXP5_MAX_NFEV = 60               # max function evaluations of the formula-based optimizers; not specified in the paper
EXP4_PAIRS = [(1, 1), (3, 1), (5, 1), (10, 1), (1, 2), (1, 5), (1, 10), (3, 2), (3, 5), (5, 2), (5, 5)]  # (expiry, tenor) smiles of Table 1 / Table 6
EXP4_FMM_PATHS_PAPER = 1_000_000  # paths of the FMM and mapped-model Monte Carlo (Section 6.1)
