"""Second-step calibration of the (N+1)-factor correlation matrix (paper Section 6.2 step 2, Tables 4-5).

Requires results/exp2_*.csv from exp.exp2_first_step. Run: python -m exp.exp3_second_step [--full] [--h 0.5 0.2]
"""

import argparse
import time
from typing import List, Optional

import numpy as np
import pandas as pd

from src import config
from src.engines import McEngine
from src.first_step import load_first_step
from src.market import build_market
from src.paper_values import TABLE4, TABLE4_FIRST_ROW, TABLE5_FIRST_ROW
from src.rough_mc import NoiseBank
from src.second_step import calibrate_second_step, make_params


def run(full: bool = False, h_values: Optional[List[float]] = None) -> dict:
    """Calibrate the correlation matrix for each H; saves the 10 x 10 matrix of factors 2..11 (Tables 4-5 analogue)."""
    n_paths = config.N_PATHS_CAL_PAPER if full else config.EXP3_PATHS_CAL
    mkt = build_market()
    bank = NoiseBank(n_paths)
    engine = McEngine(bank, n_paths)
    out = {}
    for h in h_values or config.EXP3_H_VALUES:
        t0 = time.time()
        fs = load_first_step(h)
        params = make_params(mkt, h, fs["kappa"], fs["alpha"], fs["rho0"])
        res = calibrate_second_step(engine, mkt, params, verbose=True)
        corr = res["corr"]
        assert np.allclose(np.diag(corr), 1.0) and np.linalg.eigvalsh(corr).min() > -1e-8
        out[h] = res
        sub = pd.DataFrame(corr[2:, 2:], index=range(2, 12), columns=range(2, 12))
        sub.to_csv(f"results/exp3_corr_H{h}.csv", float_format="%.4f")
        pd.DataFrame(res["omega"]).to_csv(f"results/exp3_omega_H{h}.csv", index=False, float_format="%.6f")
        rows = pd.DataFrame({"row": list(res["rmse_by_row"]), "rmse_pct": [100 * v for v in res["rmse_by_row"].values()]})
        rows.to_csv(f"results/exp3_row_rmse_H{h}.csv", index=False, float_format="%.4f")
        first = TABLE4_FIRST_ROW if np.isclose(h, 0.5) else TABLE5_FIRST_ROW
        print(f"H={h}: first row {np.round(sub.iloc[0].values, 4)}\n paper     {first} ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    if 0.5 in out:
        summary["mean_abs_diff_table4"] = float(np.abs(out[0.5]["corr"][2:, 2:] - np.array(TABLE4)).mean())
    up = np.triu_indices(10, 1)
    for h, res in out.items():
        summary[f"mean_offdiag_corr_H{h}"] = float(res["corr"][2:, 2:][up].mean())
    pd.DataFrame([summary]).to_csv("results/exp3_summary.csv", index=False, float_format="%.4f")
    print(summary)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's 1,000,000 paths inside the optimizer")
    ap.add_argument("--h", type=float, nargs="*", default=None)
    a = ap.parse_args()
    run(a.full, a.h)
