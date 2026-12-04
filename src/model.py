"""Rough SABR forward market model parametrization and the mapping to the forward swap model (paper Sections 3-4, 6.2).

Public signatures
-----------------
gamma_kernel_integral(t, h, i, theta) -> ndarray
interpolate_rho0(rho_nodes, nodes, n) -> ndarray (index 0..n, index 0 unused)
xi_curve(j, t, alpha, rho0, r0, kappa, h, theta) -> ndarray
swap_variance_curve(i_exp, j_end, t, xi_fn, corr, pis) -> ndarray
"""

from typing import Callable, Sequence

import numpy as np

from src import config


def gamma_kernel_integral(t: np.ndarray, h: float, i: int, theta: float = config.THETA) -> np.ndarray:
    """int_0^t (t-s)^{H-1/2} gamma_i(s) ds in closed form (gamma_i of Eq. (14))."""
    t = np.asarray(t, dtype=float)
    a1, a2 = h + 0.5, h + 1.5
    t_prev, t_i = (i - 1) * theta, i * theta
    ramp = np.maximum(t - t_prev, 0.0) ** a2 - np.maximum(t - t_i, 0.0) ** a2
    return t ** a1 / a1 - ramp / (a1 * a2 * theta)


def interpolate_rho0(rho_nodes: Sequence[float], nodes: Sequence[int] = config.SMILE_NODES,
                     n: int = config.N_TENORS) -> np.ndarray:
    """rho_{0,i}, i = 1..n, by linear interpolation across ``nodes`` and flat extrapolation (Section 6.2)."""
    out = np.full(n + 1, np.nan)
    idx = np.arange(1, n + 1)
    out[1:] = np.interp(idx, nodes, rho_nodes)
    return out


def xi_curve(j: int, t: np.ndarray, alpha: np.ndarray, rho0: np.ndarray, r0: np.ndarray,
             kappa: float, h: float, theta: float = config.THETA, n: int = config.N_TENORS) -> np.ndarray:
    """Forward variance xi_j(t) of Section 6.2 with eta_i(r) = r:
    alpha_j^2 exp{kappa^2 t^{2H}/(8H) - sum_{i>j} theta eta_i(R_0^i)/(1+theta R_0^i) alpha_i rho_{0i} kappa int (t-s)^{H-1/2} gamma_i(s) ds}.
    ``alpha`` and ``rho0`` are indexed 0..n (index 0 unused); only alpha_i, i > j, enter the exponent."""
    t = np.asarray(t, dtype=float)
    expo = kappa ** 2 * t ** (2.0 * h) / (8.0 * h)
    for i in range(j + 1, n + 1):
        w = theta * r0[i] / (1.0 + theta * r0[i])
        expo = expo - w * alpha[i] * rho0[i] * kappa * gamma_kernel_integral(t, h, i, theta)
    return alpha[j] ** 2 * np.exp(expo)


def swap_variance_curve(i_exp: int, j_end: int, t: np.ndarray, xi_fn: Callable[[int, np.ndarray], np.ndarray],
                        corr: np.ndarray, pis: dict) -> np.ndarray:
    """v(t) = sum_{p,q=I+1}^{J} rho_{pq} pi_p pi_q sqrt(xi_p(t) xi_q(t))  (Eq. (22))."""
    idx = list(range(i_exp + 1, j_end + 1))
    root = np.array([np.sqrt(xi_fn(j, t)) * pis[j] for j in idx])  # (m, len(t))
    sub = corr[np.ix_(idx, idx)]
    return np.einsum("it,ij,jt->t", root, sub, root)


def swap_correlation(i_exp: int, j_end: int, rho0: np.ndarray, pis: dict, xi0: Callable[[int], float],
                     v0: float) -> float:
    """rho = (1/sqrt(v(0))) sum_{j=I+1}^{J} rho_{0j} pi_j sqrt(xi_j(0))  (Eq. (24))."""
    s = sum(rho0[j] * pis[j] * np.sqrt(xi0(j)) for j in range(i_exp + 1, j_end + 1))
    return float(s / np.sqrt(v0))
