"""First-step calibration of the rough SABR forward market model (paper Section 6.2, step 1).

Public signatures
-----------------
solve_alphas(engine, mkt, h, kappa, rho0, alpha_start=None, tol=...) -> ndarray alpha[0..N] (alpha[0], alpha[1] = NaN)
smile_fit(engine, mkt, h, kappa, rho0, alpha) -> dict(resid, iv, market_iv)   (four 1Y-tenor smiles, 9 strikes each)
evaluate(engine, mkt, h, kappa, rho_nodes, alpha_start=None) -> dict(alpha, rho0, resid, rmse)
fit(engine, mkt, h, x0=None, max_nfev=...) -> dict(kappa, rho_nodes, alpha, rho0, rmse, nfev)

``engine`` is any pricing engine with ``set_hurst(h)`` and ``iv(expiry, v_fn, kappa, rho, rel_k, sig0)``
(src/engines.py).  ``mkt`` comes from src/market.py::build_market.
"""

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src import config
from src.market import smile_inputs
from src.model import interpolate_rho0, xi_curve


def _shape_fn(j: int, alpha: np.ndarray, rho0: np.ndarray, r0: np.ndarray, kappa: float, h: float
              ) -> Callable[[np.ndarray], np.ndarray]:
    """xi_j(t) / alpha_j^2 (the exponent of xi_j depends on alpha_i, i > j, only)."""
    tmp = alpha.copy()
    tmp[j] = 1.0
    return lambda t: xi_curve(j, t, tmp, rho0, r0, kappa, h)


def solve_alphas(engine, mkt: Dict[str, object], h: float, kappa: float, rho0: np.ndarray,
                 alpha_start: Optional[np.ndarray] = None, tol: float = config.EXP2_ALPHA_TOL,
                 max_iter: int = 15) -> np.ndarray:
    """alpha_i, i = N..2 in this order, such that the mapped model (23) with v(t) = xi_i(t) and
    rho = rho_{0,i} reproduces the ATM implied vol of the 1Y-tenor swaption with expiry T_{i-1}."""
    n = config.N_TENORS
    alpha = np.full(n + 1, np.nan)
    r0 = mkt["R0"]
    for i in range(n, 1, -1):
        expiry = float(i - 1)
        target = mkt["atm_fn"](expiry, 1.0)
        shape = _shape_fn(i, alpha, rho0, r0, kappa, h)
        scale = alpha_start[i] if alpha_start is not None and np.isfinite(alpha_start[i]) else target
        for _ in range(max_iter):
            iv = engine.iv(expiry, lambda t, s=scale: s * s * shape(t), kappa, rho0[i], np.array([1.0]), scale)[0]
            if not np.isfinite(iv):
                scale *= 0.9
                continue
            if abs(iv - target) < tol:
                break
            scale *= target / iv
        alpha[i] = scale
    return alpha


def smile_fit(engine, mkt: Dict[str, object], h: float, kappa: float, rho0: np.ndarray, alpha: np.ndarray
              ) -> Dict[str, np.ndarray]:
    """Model minus market implied vols on the four 1Y-tenor smiles (nodes J = I + 1)."""
    r0 = mkt["R0"]
    res, ivs, mkt_ivs = [], [], []
    for expiry, j in zip(config.SMILE_EXPIRIES, config.SMILE_NODES):
        s = smile_inputs(mkt, expiry, 1)
        shape = _shape_fn(j, alpha, rho0, r0, kappa, h)
        iv = engine.iv(float(expiry), lambda t, a=alpha[j]: a * a * shape(t), kappa, rho0[j], s["rel_k"], alpha[j])
        ivs.append(iv)
        mkt_ivs.append(s["iv"])
        res.append(np.where(np.isfinite(iv), iv - s["iv"], 1.0))
    return {"resid": np.concatenate(res), "iv": np.array(ivs), "market_iv": np.array(mkt_ivs)}


def evaluate(engine, mkt: Dict[str, object], h: float, kappa: float, rho_nodes, alpha_start=None
             ) -> Dict[str, object]:
    """One evaluation of the model smile discrepancy for (kappa, rho_{0,2}, rho_{0,4}, rho_{0,6}, rho_{0,11})."""
    engine.set_hurst(h)
    rho0 = interpolate_rho0(rho_nodes)
    alpha = solve_alphas(engine, mkt, h, kappa, rho0, alpha_start)
    fit_res = smile_fit(engine, mkt, h, kappa, rho0, alpha)
    resid = fit_res["resid"]
    return {"alpha": alpha, "rho0": rho0, "resid": resid, "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "iv": fit_res["iv"], "market_iv": fit_res["market_iv"]}


def fit(engine, mkt: Dict[str, object], h: float, x0: Optional[np.ndarray] = None, max_nfev: int = 25
        ) -> Dict[str, object]:
    """Minimize the sum of squared smile IV differences over (kappa, rho_{0,2}, rho_{0,4}, rho_{0,6}, rho_{0,11});
    alpha_i is re-solved by ATM matching at every evaluation (Section 6.2)."""
    if x0 is None:
        x0 = np.array([config.EXP2_KAPPA_START] + [config.EXP2_RHO_START] * len(config.SMILE_NODES))
    state = {"alpha": None}

    def resid(x: np.ndarray) -> np.ndarray:
        out = evaluate(engine, mkt, h, x[0], x[1:], state["alpha"])
        state["alpha"] = out["alpha"]
        return out["resid"]

    lo = [config.EXP2_KAPPA_BOUNDS[0]] + [config.EXP2_RHO_BOUNDS[0]] * len(config.SMILE_NODES)
    hi = [config.EXP2_KAPPA_BOUNDS[1]] + [config.EXP2_RHO_BOUNDS[1]] * len(config.SMILE_NODES)
    sol = least_squares(resid, x0, bounds=(lo, hi), diff_step=1e-3, x_scale=[1.0] + [0.3] * len(config.SMILE_NODES),
                        max_nfev=max_nfev)
    return {"kappa": float(sol.x[0]), "rho_nodes": sol.x[1:].copy(), "x": sol.x.copy(), "nfev": int(sol.nfev)}


def load_first_step(h: float, table_path: str = "results/exp2_table3.csv",
                    nodes_path: str = "results/exp2_alpha_rho_all_nodes.csv") -> Dict[str, object]:
    """Saved first-step result for Hurst exponent ``h``: dict(h, kappa, alpha[0..N], rho0[0..N]) (index 0/1 of alpha NaN)."""
    table = pd.read_csv(table_path)
    nodes = pd.read_csv(nodes_path)
    row, nrow = table[np.isclose(table["H"], h)], nodes[np.isclose(nodes["H"], h)]
    if row.empty or nrow.empty:
        raise KeyError(f"no first-step result for H={h} in {table_path}")
    n = config.N_TENORS
    alpha = np.full(n + 1, np.nan)
    rho0 = np.zeros(n + 1)
    for i in range(1, n + 1):
        rho0[i] = float(nrow[f"rho_0_{i}"].iloc[0])
        if i >= 2:
            alpha[i] = float(nrow[f"alpha_{i}"].iloc[0])
    rho0[0] = 1.0
    return {"h": h, "kappa": float(row["kappa"].iloc[0]), "alpha": alpha, "rho0": rho0}
