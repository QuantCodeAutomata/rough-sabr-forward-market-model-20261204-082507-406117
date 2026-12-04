"""First-step joint calibration of the rough SABR FMM to the 1Y-tenor smiles (paper Section 6.2 step 1, Table 3).

Run: python -m exp.exp2_first_step [--full] [--h 0.2 0.5]
"""

import argparse
import time
from typing import List, Optional

import numpy as np
import pandas as pd

from src import config
from src.engines import McEngine
from src.first_step import evaluate, fit
from src.market import build_market
from src.paper_values import TABLE3
from src.rough_mc import NoiseBank


def run(full: bool = False, h_values: Optional[List[float]] = None) -> pd.DataFrame:
    """Calibrate (kappa, rho_{0,i}, alpha_i) for each H; reports the Table 3 analogue."""
    n_cal = config.N_PATHS_CAL_PAPER if full else config.N_PATHS_CAL_RUN
    n_final = config.N_PATHS_PAPER if full else config.N_PATHS_RUN
    h_values = h_values or config.H_GRID
    mkt = build_market()
    bank = NoiseBank(max(n_cal, n_final))
    cal_engine, final_engine = McEngine(bank, n_cal), McEngine(bank, n_final)
    rows, alphas, x0 = [], [], None
    for h in h_values:
        t0 = time.time()
        bank.set_hurst(h)
        sol = fit(cal_engine, mkt, h, x0)
        x0 = sol["x"]
        out = evaluate(final_engine, mkt, h, sol["kappa"], sol["rho_nodes"])
        n = config.SMILE_NODES
        row = {"H": h, "kappa": sol["kappa"], "rmse_pct": 100 * out["rmse"], "nfev": sol["nfev"]}
        row.update({f"alpha_{i}": out["alpha"][i] for i in n})
        row.update({f"rho_0_{i}": out["rho0"][i] for i in n})
        rows.append(row)
        alphas.append({"H": h, **{f"alpha_{i}": out["alpha"][i] for i in range(2, config.N_TENORS + 1)},
                       **{f"rho_0_{i}": out["rho0"][i] for i in range(1, config.N_TENORS + 1)}})
        print(f"H={h} kappa={sol['kappa']:.4f} rmse={100 * out['rmse']:.3f}% rho={np.round(sol['rho_nodes'], 3)} "
              f"alpha={np.round([out['alpha'][i] for i in n], 3)} ({time.time() - t0:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv("results/exp2_table3.csv", index=False, float_format="%.5f")
    pd.DataFrame(alphas).to_csv("results/exp2_alpha_rho_all_nodes.csv", index=False, float_format="%.5f")
    paper = pd.DataFrame([{"H": h, "kappa": v["kappa"], "rmse_pct": 100 * v["rmse"],
                           **{f"alpha_{i}": a for i, a in zip(config.SMILE_NODES, v.get("alpha", [np.nan] * 4))},
                           **{f"rho_0_{i}": r for i, r in zip(config.SMILE_NODES, v.get("rho", [np.nan] * 4))}}
                          for h, v in TABLE3.items()])
    paper.to_csv("results/exp2_table3_paper.csv", index=False, float_format="%.5f")
    print(table.round(4).to_string())
    print("RMSE-minimizing H:", table.loc[table["rmse_pct"].idxmin(), "H"])
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's 1,000,000 paths inside the optimizer")
    ap.add_argument("--h", type=float, nargs="*", default=None, help="subset of Hurst exponents")
    a = ap.parse_args()
    run(a.full, a.h)
