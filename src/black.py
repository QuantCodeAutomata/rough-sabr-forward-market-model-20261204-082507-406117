"""Black-76 call prices, implied volatilities and the Hagan lognormal SABR formula."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from src import config


def black_call(forward: float, strike: np.ndarray, total_var: np.ndarray) -> np.ndarray:
    """Undiscounted Black-76 call price with total variance sigma^2 T (lognormal)."""
    strike = np.asarray(strike, dtype=float)
    w = np.sqrt(np.maximum(np.asarray(total_var, dtype=float), 1e-300))
    d1 = (np.log(forward / strike) + 0.5 * w * w) / w
    return forward * ndtr(d1) - strike * ndtr(d1 - w)


def implied_vol(price: np.ndarray, forward: float, strike: np.ndarray, expiry: float) -> np.ndarray:
    """Black-76 lognormal implied volatility by vectorised bisection; NaN outside no-arbitrage bounds."""
    price = np.atleast_1d(np.asarray(price, dtype=float))
    strike = np.broadcast_to(np.asarray(strike, dtype=float), price.shape)
    lo = np.full(price.shape, config.IV_FLOOR)
    hi = np.full(price.shape, config.IV_CAP)
    intrinsic = np.maximum(forward - strike, 0.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = black_call(forward, strike, mid * mid * expiry) < price
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    iv = 0.5 * (lo + hi)
    bad = (price <= intrinsic + 1e-14) | (price >= forward)
    return np.where(bad, np.nan, iv)


def hagan_lognormal_vol(strike: np.ndarray, forward: float, expiry: float,
                        alpha: float, rho: float, volvol: float) -> np.ndarray:
    """Hagan et al. (2002) lognormal (beta = 1) SABR implied volatility, Eq. (B.67) with beta = 1.

    Custom implementation (no SABR package available); alpha is the initial volatility,
    volvol the SABR vol-of-vol nu.
    """
    k = np.asarray(strike, dtype=float)
    z = volvol / alpha * np.log(forward / k)
    sq = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    x = np.log((sq + z - rho) / (1.0 - rho))
    ratio = np.where(np.abs(z) < 1e-8, 1.0, z / np.where(np.abs(x) < 1e-300, 1.0, x))
    corr = 1.0 + (rho * volvol * alpha / 4.0 + (2.0 - 3.0 * rho ** 2) * volvol ** 2 / 24.0) * expiry
    return alpha * ratio * corr


def calibrate_hagan(strike: np.ndarray, forward: float, expiry: float, market_iv: np.ndarray,
                    atm_iv: float, x0: tuple = (-0.4, 0.8)) -> dict:
    """Calibrate (rho, nu) of the lognormal SABR formula with alpha fixed so that the ATM
    volatility of the formula equals ``atm_iv``; least squares over the smile strikes."""

    def alpha_from_atm(rho: float, nu: float) -> float:
        # ATM formula: sigma_ATM = alpha (1 + (rho nu alpha/4 + (2-3 rho^2) nu^2/24) T)
        a = rho * nu * expiry / 4.0
        b = 1.0 + (2.0 - 3.0 * rho ** 2) * nu ** 2 * expiry / 24.0
        # a alpha^2 + b alpha - atm = 0
        if abs(a) < 1e-14:
            return atm_iv / b
        return (-b + np.sqrt(b * b + 4.0 * a * atm_iv)) / (2.0 * a)

    def resid(x: np.ndarray) -> np.ndarray:
        rho, nu = x
        alpha = alpha_from_atm(rho, nu)
        return hagan_lognormal_vol(strike, forward, expiry, alpha, rho, nu) - market_iv

    sol = least_squares(resid, np.array(x0), bounds=([-0.999, 1e-3], [0.999, 10.0]))
    rho, nu = sol.x
    return {"rho": rho, "nu": nu, "alpha": alpha_from_atm(rho, nu), "rmse": float(np.sqrt(np.mean(sol.fun ** 2)))}
