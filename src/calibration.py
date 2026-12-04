"""Shared calibration helpers: ATM matching of the variance level, smile pricing and residuals.

Public signatures
-----------------
rel_strikes(s0, offsets) -> ndarray
match_scale(bank, expiry, shape_v, kappa, rho, target_atm_iv, n_paths, scale0=None, tol=...) -> float
price_mapped_smile(bank, expiry, shape_v, scale, kappa, rho, rel_k, n_paths) -> dict(price, se, iv)
atm_surface(smiles, s0_by_pair) -> callable(expiry, tenor) -> ATM IV
rmse(x) -> float
"""

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from src import config
from src.rough_mc import NoiseBank, price_rough_bergomi


def rel_strikes(s0: float, offsets: np.ndarray) -> np.ndarray:
    """Relative strikes K/S_0 with K = S_0 + offset (Section 6.1)."""
    k = 1.0 + np.asarray(offsets, dtype=float) / s0
    assert np.all(k > 0), "strike offsets must keep the strike positive"
    return k


def price_mapped_smile(bank: NoiseBank, expiry: float, shape_v: Callable[[np.ndarray], np.ndarray], scale: float,
                       kappa: float, rho: float, rel_k: np.ndarray, n_paths: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Price model (23) with v(t) = scale^2 * shape_v(t); control-variate volatility = ``scale``."""
    return price_rough_bergomi(bank, expiry, lambda t: scale ** 2 * shape_v(t), kappa, rho, rel_k, scale, n_paths)


def match_scale(bank: NoiseBank, expiry: float, shape_v: Callable[[np.ndarray], np.ndarray], kappa: float,
                rho: float, target_atm_iv: float, n_paths: Optional[int] = None, scale0: Optional[float] = None,
                tol: float = config.EXP2_ALPHA_TOL, max_iter: int = 15) -> float:
    """Find scale (= sqrt(v(0)) or alpha) so that the model ATM implied volatility equals ``target_atm_iv``.

    Fixed-point iteration scale <- scale * target / model_iv, which converges quickly because the ATM
    implied vol is almost proportional to the volatility level; common random numbers make the map smooth.
    """
    scale = scale0 if scale0 is not None else target_atm_iv / np.sqrt(shape_v(np.array([0.0]))[0])
    for _ in range(max_iter):
        iv = price_mapped_smile(bank, expiry, shape_v, scale, kappa, rho, np.array([1.0]), n_paths)["iv"][0]
        if not np.isfinite(iv):
            scale *= 0.9
            continue
        if abs(iv - target_atm_iv) < tol:
            break
        scale *= target_atm_iv / iv
    return float(scale)


def atm_surface(atm_points: Dict[Tuple[int, int], float]) -> Callable[[float, float], float]:
    """ATM implied-vol surface over (expiry, tenor): linear interpolation of the available quotes,
    nearest-quote extrapolation outside their convex hull."""
    pts = np.array(list(atm_points.keys()), dtype=float)
    vals = np.array(list(atm_points.values()), dtype=float)
    lin = LinearNDInterpolator(pts, vals)
    near = NearestNDInterpolator(pts, vals)

    def f(expiry: float, tenor: float) -> float:
        v = lin(expiry, tenor)
        return float(near(expiry, tenor) if np.isnan(v) else v)

    return f


def rmse(x: np.ndarray) -> float:
    """Root mean square of residuals."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2)))
