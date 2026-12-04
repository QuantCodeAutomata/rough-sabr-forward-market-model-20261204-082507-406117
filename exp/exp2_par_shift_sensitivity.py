"""Sensitivity of the first-step calibration (Table 3) to a parallel shift of the discount curve inputs.

The swap curve is proxied by Treasury par yields; this run shifts them by PAR_YIELD_SHIFT_SENSITIVITY and
repeats the first-step fit for a subset of Hurst exponents with the optimizer path count of the main run.
Run: python -m exp.exp2_par_shift_sensitivity
"""

import time

import pandas as pd

from src import config
from src.engines import McEngine
from src.first_step import evaluate, fit
from src.market import build_market
from src.rough_mc import NoiseBank

H_SUBSET = (0.5, 0.2, 0.1)  # Hurst exponents of the sensitivity run


def run() -> pd.DataFrame:
    """First-step kappa and RMSE (vol points) for the shifted curve; written to results/exp2_par_shift_sensitivity.csv."""
    config.PAR_YIELD_SHIFT = config.PAR_YIELD_SHIFT_SENSITIVITY
    mkt = build_market()
    bank = NoiseBank(config.N_PATHS_CAL_RUN)
    engine = McEngine(bank, config.N_PATHS_CAL_RUN)
    rows, x0 = [], None
    for h in H_SUBSET:
        t0 = time.time()
        bank.set_hurst(h)
        sol = fit(engine, mkt, h, x0)
        x0 = sol["x"]
        out = evaluate(engine, mkt, h, sol["kappa"], sol["rho_nodes"])
        rows.append({"H": h, "par_yield_shift": config.PAR_YIELD_SHIFT, "kappa": sol["kappa"],
                     "rmse_pct": 100.0 * out["rmse"]})
        print(f"H={h} kappa={sol['kappa']:.4f} rmse={100 * out['rmse']:.3f}% ({time.time() - t0:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv("results/exp2_par_shift_sensitivity.csv", index=False, float_format="%.5f")
    return table


if __name__ == "__main__":
    run()
