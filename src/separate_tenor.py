"""Separate-tenor calibration of the rough Bergomi forward swap model (23) to one smile (paper Section 6.1).

Public signatures
-----------------
calibrate_smile(bank, expiry, rel_k, market_iv, atm_iv, h, n_paths, kappa0, rho0) -> dict(kappa, rho, sqrt_v0, rmse)
calibrate_smile_engine(engine, expiry, rel_k, market_iv, atm_iv, h, kappa0, rho0) -> dict(kappa, rho, sqrt_v0, rmse)
price_calibrated(bank, expiry, rel_k, atm_iv, h, kappa, rho, n_paths) -> dict(price, se, iv, sqrt_v0)
"""

from typing import Dict, Optional

import numpy as np
from scipy.optimize import least_squares

from src import config
from src.calibration import match_scale, price_mapped_smile, rmse
from src.rough_mc import NoiseBank


def shape_v(h: float, kappa: float):
    """Initial variance curve shape v(t)/v(0) = exp(kappa^2 t^{2H}/(8H)) so that E[sqrt(V_t)] = sqrt(v(0)) (Section 6.1)."""
    return lambda t: np.exp(kappa ** 2 * np.asarray(t) ** (2.0 * h) / (8.0 * h))


def price_calibrated(bank: NoiseBank, expiry: float, rel_k: np.ndarray, atm_iv: float, h: float, kappa: float,
                     rho: float, n_paths: Optional[int] = None, scale0: Optional[float] = None) -> Dict[str, object]:
    """Match v(0) to the ATM implied vol, then price the smile strikes."""
    bank.set_hurst(h)
    sh = shape_v(h, kappa)
    scale = match_scale(bank, expiry, sh, kappa, rho, atm_iv, n_paths, scale0)
    res = price_mapped_smile(bank, expiry, sh, scale, kappa, rho, rel_k, n_paths)
    res["sqrt_v0"] = scale
    return res


def calibrate_smile(bank: NoiseBank, expiry: float, rel_k: np.ndarray, market_iv: np.ndarray, atm_iv: float,
                    h: float, n_paths: Optional[int] = None, kappa0: float = 1.5, rho0: float = -0.5
                    ) -> Dict[str, float]:
    """Least squares over (kappa, rho) of model-minus-market IV on the smile strikes (ATM included), with
    v(0) re-matched to the ATM volatility inside each evaluation (Section 6.1)."""
    state = {"scale": atm_iv}

    def resid(x: np.ndarray) -> np.ndarray:
        kappa, rho = x
        out = price_calibrated(bank, expiry, rel_k, atm_iv, h, kappa, rho, n_paths, state["scale"])
        state["scale"] = out["sqrt_v0"]
        iv = out["iv"]
        return np.where(np.isfinite(iv), iv - market_iv, 1.0)

    lo = [config.EXP1_KAPPA_BOUNDS[0], config.EXP1_RHO_BOUNDS[0]]
    hi = [config.EXP1_KAPPA_BOUNDS[1], config.EXP1_RHO_BOUNDS[1]]
    sol = least_squares(resid, [kappa0, rho0], bounds=(lo, hi), diff_step=1e-3, x_scale=[1.0, 0.5], max_nfev=40)
    kappa, rho = sol.x
    return {"kappa": float(kappa), "rho": float(rho), "sqrt_v0": state["scale"], "rmse": rmse(sol.fun)}


def calibrate_smile_engine(engine, expiry: float, rel_k: np.ndarray, market_iv: np.ndarray, atm_iv: float, h: float,
                           kappa0: float = 1.5, rho0: float = -0.5) -> Dict[str, float]:
    """Same calibration as ``calibrate_smile`` for any engine of src/engines.py-type (``iv`` method), e.g. the
    rough SABR formula engine (Appendix B). v(0) is matched to the ATM implied volatility inside each evaluation."""
    engine.set_hurst(h)
    state = {"scale": atm_iv}

    def model_iv(kappa: float, rho: float, k: np.ndarray) -> np.ndarray:
        sh = shape_v(h, kappa)
        scale = state["scale"]
        for _ in range(15):
            iv = engine.iv(expiry, lambda t: scale ** 2 * sh(t), kappa, rho, np.array([1.0]), scale)[0]
            if abs(iv - atm_iv) < config.EXP2_ALPHA_TOL:
                break
            scale *= atm_iv / iv
        state["scale"] = scale
        return engine.iv(expiry, lambda t: scale ** 2 * sh(t), kappa, rho, k, scale)

    def resid(x: np.ndarray) -> np.ndarray:
        iv = model_iv(x[0], x[1], rel_k)
        return np.where(np.isfinite(iv), iv - market_iv, 1.0)

    lo = [config.EXP1_KAPPA_BOUNDS[0], config.EXP1_RHO_BOUNDS[0]]
    hi = [config.EXP1_KAPPA_BOUNDS[1], config.EXP1_RHO_BOUNDS[1]]
    sol = least_squares(resid, [kappa0, rho0], bounds=(lo, hi), diff_step=1e-4, x_scale=[1.0, 0.5], max_nfev=100)
    return {"kappa": float(sol.x[0]), "rho": float(sol.x[1]), "sqrt_v0": state["scale"], "rmse": rmse(sol.fun)}
