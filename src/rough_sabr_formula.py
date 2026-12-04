"""Rough SABR formula of Fukasawa and Gatheral (2022, eq. (6.1) with the interpolated solution (5.2)).

Short-maturity approximation of the Black implied volatility of the rough Bergomi-type model (23):

    Sigma(k, T) = Sigma(0, T) * |y| / sqrt(G_A(y)),     y = kappa T^{H-1/2} k / U,   k = log(K / S_0),
    U^2 = (1/T) int_0^T v(s) ds,  Sigma(0, T) = U,
    G_A(y) = (2H+1)^2 { 3(1-2H)/(2H+3) G_0(y/(2H+1)) + 2H/(2H+3) G_{1/2}(2y/(2H+1)) }.

Public signatures
-----------------
rough_sabr_iv(expiry, v_fn, kappa, rho, h, rel_k) -> ndarray of lognormal implied vols
RoughSabrEngine().set_hurst(h); .iv(expiry, v_fn, kappa, rho, rel_k, sig0) -> ndarray
    (same interface as src/engines.py::McEngine; ``sig0`` is ignored, the formula needs no control variate)
"""

from typing import Callable, Optional

import numpy as np

_RHO_CLIP = 1.0 - 1e-6
_QUAD_X, _QUAD_W = np.polynomial.legendre.leggauss(64)


def _g0(y: np.ndarray, rho: float) -> np.ndarray:
    """G_0(y): explicit H = 0 solution of the ODE (5.1) of Fukasawa-Gatheral."""
    s = np.sqrt(1.0 - rho ** 2)
    return np.log1p(2.0 * rho * y + y ** 2) + 2.0 * rho / s * (np.arctan(rho / s) - np.arctan((y + rho) / s))


def _g_half(y: np.ndarray, rho: float) -> np.ndarray:
    """G_{1/2}(y) = g(y)^2 with the lognormal-SABR solution g of (4.2)."""
    root = np.sqrt(1.0 + rho * y + 0.25 * y ** 2)
    return (2.0 * np.log((root - rho - 0.5 * y) / (1.0 - rho))) ** 2


def g_interp(y: np.ndarray, rho: float, h: float) -> np.ndarray:
    """G_A(y) of (5.2), matching G_0 at H = 0 and G_{1/2} at H = 1/2 and the exact ATM skew."""
    rho = float(np.clip(rho, -_RHO_CLIP, _RHO_CLIP))
    c = 2.0 * h + 1.0
    return c ** 2 * (3.0 * (1.0 - 2.0 * h) / (2.0 * h + 3.0) * _g0(y / c, rho)
                     + 2.0 * h / (2.0 * h + 3.0) * _g_half(2.0 * y / c, rho))


def mean_vol(expiry: float, v_fn: Callable[[np.ndarray], np.ndarray]) -> float:
    """U = sqrt((1/T) int_0^T v(s) ds) by Gauss-Legendre quadrature in u with s = T u^3 (handles the s^{2H} cusp)."""
    u = 0.5 * (_QUAD_X + 1.0)
    w = 0.5 * _QUAD_W
    s = expiry * u ** 3
    return float(np.sqrt(np.sum(w * 3.0 * u ** 2 * np.asarray(v_fn(s), dtype=float))))


def rough_sabr_iv(expiry: float, v_fn: Callable[[np.ndarray], np.ndarray], kappa: float, rho: float, h: float,
                  rel_k: np.ndarray) -> np.ndarray:
    """Black implied volatilities of the mapped model (23) at strikes K = rel_k * S_0 (formula (6.1))."""
    rel_k = np.asarray(rel_k, dtype=float)
    u = mean_vol(expiry, v_fn)
    k = np.log(rel_k)
    y = kappa * expiry ** (h - 0.5) * k / u
    out = np.full_like(y, u)
    nz = np.abs(y) > 1e-8
    g = g_interp(y[nz], rho, h)
    out[nz] = u * np.abs(y[nz]) / np.sqrt(g)
    return out


class RoughSabrEngine:
    """Formula-based pricing engine with the interface of McEngine (Appendix B)."""

    def __init__(self) -> None:
        self.h: Optional[float] = None

    def set_hurst(self, h: float) -> None:
        self.h = h

    def iv(self, expiry: float, v_fn: Callable[[np.ndarray], np.ndarray], kappa: float, rho: float,
           rel_k: np.ndarray, sig0: float = 0.0) -> np.ndarray:
        assert self.h is not None, "call set_hurst first"
        return rough_sabr_iv(expiry, v_fn, kappa, rho, self.h, rel_k)
