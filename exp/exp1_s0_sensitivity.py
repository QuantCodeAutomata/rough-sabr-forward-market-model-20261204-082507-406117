"""Sensitivity of the Hagan-formula vol-of-vol (Table 2, first row) to the level of the forward swap rate.

The strike grid is K_ATM + fixed offsets, so the forward level S_0 changes the relative strikes of each smile.
Run: python -m exp.exp1_s0_sensitivity
"""

import numpy as np
import pandas as pd

from src import config
from src.black import calibrate_hagan
from src.market import build_market, smile_inputs

S0_SHIFTS = (-0.01, -0.005, 0.0, 0.005, 0.01)  # parallel shift of S_0 in absolute rate units


def run() -> pd.DataFrame:
    """Hagan 2*nu and fit RMSE (vol points) per expiry for each parallel shift of the forward swap rate."""
    mkt = build_market()
    rows = []
    for shift in S0_SHIFTS:
        row = {"s0_shift": shift}
        for expiry in config.SMILE_EXPIRIES:
            s = smile_inputs(mkt, expiry, 1)
            fwd = s["S0"] + shift
            res = calibrate_hagan(fwd + np.asarray(s["offsets"]), fwd, float(expiry), np.asarray(s["iv"]), s["atm_iv"])
            row[f"2nu_{expiry}Y"] = res["nu"] * 2.0
            row[f"rmse_pts_{expiry}Y"] = 100.0 * res["rmse"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv("results/exp1_s0_sensitivity.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run()
