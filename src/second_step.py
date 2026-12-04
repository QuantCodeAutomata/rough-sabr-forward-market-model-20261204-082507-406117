"""Mapping of the FMM to forward swap models and second-step calibration of the correlation matrix
(paper Sections 4, 6.2 step 2).

Public signatures
-----------------
angle_factor(omega) -> ndarray (N+1, N+1) lower-triangular B with unit-norm rows
fixed_angles(rho0) -> ndarray (N+1, N+1) angles with the pinned entries set, free entries NaN
free_slots(i) -> list[int]                       free angle columns of row i (i >= 3)
assemble_omega(base, row_values) -> ndarray      writes free angles of rows into ``base``
mapped_swaption(mkt, params, corr, expiry, tenor) -> dict(v_fn, rho, sig0, S0, A0, rel_k..., pi)
mapped_iv(engine, mkt, params, corr, expiry, tenor, offsets=None) -> ndarray of implied vols
calibrate_second_step(engine, mkt, params, h, ...) -> dict(corr, omega, rmse_by_row)

``params`` is a dict(h, kappa, alpha (0..N), rho0 (0..N), r0) produced by ``make_params``.
"""

from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.optimize import least_squares

from src import config
from src.market import smile_inputs
from src.model import swap_correlation, swap_variance_curve, xi_curve
from src.curve import swap_quantities


def angle_factor(omega: np.ndarray) -> np.ndarray:
    """Lower-triangular B of Section 6.2 (Rapisarda et al. 2007): b_{i,0} = cos w_{i,0},
    b_{i,j} = cos w_{i,j} prod_{k<j} sin w_{i,k} (0 < j < i), b_{i,i} = prod_{k<i} sin w_{i,k}; b_{0,0} = 1."""
    n1 = omega.shape[0]
    b = np.zeros((n1, n1))
    b[0, 0] = 1.0
    for i in range(1, n1):
        sin_prod = 1.0
        for j in range(i):
            b[i, j] = np.cos(omega[i, j]) * sin_prod
            sin_prod *= np.sin(omega[i, j])
        b[i, i] = sin_prod
    return b


def correlation_from_angles(omega: np.ndarray) -> np.ndarray:
    """Sigma = B B^T."""
    b = angle_factor(omega)
    return b @ b.T


def fixed_angles(rho0: np.ndarray, n: int = config.N_TENORS) -> np.ndarray:
    """Pinned angles: cos w_{i,0} = rho_{0,i}; cos w_{2,1} = 1; cos w_{i,2} = 0 (i >= 3). Free entries are NaN."""
    om = np.full((n + 1, n + 1), np.nan)
    for i in range(1, n + 1):
        om[i, 0] = np.arccos(np.clip(rho0[i], -1.0, 1.0))
    om[2, 1] = 0.0
    for i in range(3, n + 1):
        om[i, 2] = 0.5 * np.pi
    return om


def free_slots(i: int) -> List[int]:
    """Columns j (1 <= j < i) of row i that are calibrated; rows 1 and 2 are fully determined."""
    if i < 3:
        return []
    return [j for j in range(1, i) if j != 2]


def assemble_omega(base: np.ndarray, row: int, values: np.ndarray) -> np.ndarray:
    """Copy of ``base`` with the free angles of ``row`` set to ``values``."""
    om = base.copy()
    for j, v in zip(free_slots(row), values):
        om[row, j] = v
    return om


def make_params(mkt: Dict[str, object], h: float, kappa: float, alpha: np.ndarray, rho0: np.ndarray
                ) -> Dict[str, object]:
    """Bundle of first-step results used by the mapping."""
    return {"h": h, "kappa": kappa, "alpha": np.asarray(alpha, float), "rho0": np.asarray(rho0, float),
            "r0": mkt["R0"]}


def mapped_swaption(mkt: Dict[str, object], params: Dict[str, object], corr: np.ndarray, expiry: int, tenor: int
                    ) -> Dict[str, object]:
    """Mapped forward swap model (23) of the swaption (I = expiry, J = I + tenor): v(t) of Eq. (22), rho of Eq. (24)."""
    i_exp, j_end = expiry, expiry + tenor
    q = swap_quantities(mkt["P"], i_exp, j_end)
    pis = q["pi"]

    def xi_fn(j: int, t: np.ndarray) -> np.ndarray:
        return xi_curve(j, t, params["alpha"], params["rho0"], params["r0"], params["kappa"], params["h"])

    def v_fn(t: np.ndarray) -> np.ndarray:
        return swap_variance_curve(i_exp, j_end, t, xi_fn, corr, pis)

    v0 = float(v_fn(np.array([0.0]))[0])
    rho = swap_correlation(i_exp, j_end, params["rho0"], pis, lambda j: float(xi_fn(j, np.array([0.0]))[0]), v0)
    return {"v_fn": v_fn, "rho": rho, "sig0": float(np.sqrt(v0)), "S0": q["S0"], "A0": q["A0"], "pi": pis,
            "expiry": float(i_exp), "xi_fn": xi_fn}


def mapped_iv(engine, mkt: Dict[str, object], params: Dict[str, object], corr: np.ndarray, expiry: int, tenor: int,
              rel_k: Optional[np.ndarray] = None) -> np.ndarray:
    """Implied vols of the mapped model; ATM only if ``rel_k`` is None."""
    m = mapped_swaption(mkt, params, corr, expiry, tenor)
    k = np.array([1.0]) if rel_k is None else rel_k
    return engine.iv(m["expiry"], m["v_fn"], params["kappa"], m["rho"], k, m["sig0"])


def coterminal(i: int) -> List[tuple]:
    """(expiry, tenor) pairs with expiry + tenor = i, expiry >= 1 year and tenor >= 2 years (Section 6.2)."""
    return [(e, i - e) for e in range(1, i - 1)]


def row_residuals(engine, mkt, params, base_omega: np.ndarray, row: int, values: np.ndarray) -> np.ndarray:
    """Model minus market ATM implied vols of the ``row``-year co-terminal swaptions."""
    omega = assemble_omega(base_omega, row, values)
    corr = correlation_from_angles(np.nan_to_num(omega, nan=0.0))
    res = []
    for e, t in coterminal(row):
        iv = mapped_iv(engine, mkt, params, corr, e, t)[0]
        res.append((iv if np.isfinite(iv) else 1.0) - mkt["atm_fn"](float(e), float(t)))
    return np.array(res)


def calibrate_second_step(engine, mkt: Dict[str, object], params: Dict[str, object], max_nfev: int = 30,
                          verbose: bool = False) -> Dict[str, object]:
    """Row-by-row (i = 3..N) calibration of the free angles on the i-year co-terminal ATM swaptions.
    Rows beyond the pinned ones are initialised at pi/3 for the first free angle and pi/2.5 otherwise."""
    engine.set_hurst(params["h"])
    n = config.N_TENORS
    omega = fixed_angles(params["rho0"], n)
    rmse_rows = {}
    for row in range(3, n + 1):
        slots = free_slots(row)
        x0 = np.full(len(slots), config.EXP3_ANGLE_START)
        base = omega.copy()
        sol = least_squares(lambda x: row_residuals(engine, mkt, params, base, row, x), x0,
                            bounds=(config.EXP3_ANGLE_BOUNDS[0], config.EXP3_ANGLE_BOUNDS[1]),
                            diff_step=1e-3, max_nfev=max_nfev)
        omega = assemble_omega(base, row, sol.x)
        rmse_rows[row] = float(np.sqrt(np.mean(sol.fun ** 2)))
        if verbose:
            print(f"  row {row}: rmse={100 * rmse_rows[row]:.3f}% nfev={sol.nfev}", flush=True)
    omega0 = np.nan_to_num(omega, nan=0.0)
    corr = correlation_from_angles(omega0)
    return {"corr": corr, "omega": omega, "rmse_by_row": rmse_rows}
