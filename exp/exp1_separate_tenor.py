"""Separate-tenor calibration of the rough Bergomi forward swap model (paper Section 6.1, Table 2).

Run: python -m exp.exp1_separate_tenor [--full]
"""

import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.black import calibrate_hagan
from src.market import build_market, smile_inputs
from src.paper_values import TABLE2_KAPPA
from src.rough_mc import NoiseBank
from src.separate_tenor import calibrate_smile, price_calibrated


def run(full: bool = False) -> pd.DataFrame:
    """Calibrate kappa per (H, expiry); returns the Table 2 analogue (rows Hagan and each H)."""
    n_cal = config.N_PATHS_CAL_PAPER if full else config.N_PATHS_CAL_RUN
    n_final = config.N_PATHS_PAPER if full else config.N_PATHS_RUN
    mkt = build_market()
    bank = NoiseBank(n_final)
    smiles = {e: smile_inputs(mkt, e, 1) for e in config.SMILE_EXPIRIES}
    hag = {e: calibrate_hagan(s["S0"] + s["offsets"], s["S0"], e, s["iv"], s["atm_iv"]) for e, s in smiles.items()}
    rows = {"Hagan (2*nu)": {f"{e}Y": 2 * hag[e]["nu"] for e in smiles}}
    detail = []
    for h in config.H_GRID:
        row = {}
        for e, s in smiles.items():
            t0 = time.time()
            bank.set_hurst(h)
            cal = calibrate_smile(bank, e, s["rel_k"], s["iv"], s["atm_iv"], h, n_cal)
            fin = price_calibrated(bank, e, s["rel_k"], s["atm_iv"], h, cal["kappa"], cal["rho"], n_final)
            res = fin["iv"] - s["iv"]
            row[f"{e}Y"] = cal["kappa"]
            detail.append({"H": h, "expiry": e, "kappa": cal["kappa"], "rho": cal["rho"], "sqrt_v0": fin["sqrt_v0"],
                           "rmse_vol_pts": 100 * float(np.sqrt(np.mean(res ** 2)))})
            print(f"H={h} {e}Y kappa={cal['kappa']:.3f} rho={cal['rho']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        rows[f"H={h}"] = row
    table = pd.DataFrame(rows).T
    table.index.name = "row"
    table.to_csv("results/exp1_table2_kappa.csv", float_format="%.4f")
    pd.DataFrame(detail).to_csv("results/exp1_calibration_details.csv", index=False, float_format="%.5f")
    pd.DataFrame([{"expiry": e, "nu": hag[e]["nu"], "rho": hag[e]["rho"], "alpha": hag[e]["alpha"],
                   "rmse_vol_pts": 100 * hag[e]["rmse"]} for e in smiles]).to_csv(
        "results/exp1_hagan.csv", index=False, float_format="%.5f")
    paper = pd.DataFrame({("Hagan (2*nu)" if k == "hagan" else f"H={k}"): v for k, v in TABLE2_KAPPA.items()},
                         index=table.columns).T
    paper.index.name = "row"
    paper.to_csv("results/exp1_table2_paper.csv", float_format="%.4f")
    rng = pd.DataFrame({"range_min": table.min(axis=1), "range_max": table.max(axis=1)})
    rng["width"] = rng["range_max"] - rng["range_min"]
    rng.to_csv("results/exp1_kappa_range.csv", float_format="%.4f")
    print(table.round(3))
    print(rng.round(3))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's 1,000,000 paths inside the optimizer")
    run(ap.parse_args().full)
