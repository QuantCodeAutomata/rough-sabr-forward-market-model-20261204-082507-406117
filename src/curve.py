"""Discount curve on the annual tenor grid T_j = j and swap-rate sensitivities (paper Section 2, Lemma 1)."""

from typing import Dict

import numpy as np

from src import config


def discount_factors_from_par(par_yields: Dict[int, float], n: int = config.N_TENORS) -> np.ndarray:
    """Bootstrap annual discount factors P_0(T_j), j = 0..n, from annual par yields.

    Par yields (decimals, by maturity in years) are linearly interpolated to every integer maturity;
    the annual-coupon par bond identity gives P_j = (1 - c_j * sum_{k<j} P_k) / (1 + c_j).
    """
    mats = np.array(sorted(par_yields))
    ys = np.array([par_yields[m] for m in mats])
    grid = np.arange(1, n + 1)
    c = np.interp(grid, mats, ys)
    p = np.ones(n + 1)
    for j in range(1, n + 1):
        p[j] = (1.0 - c[j - 1] * p[1:j].sum()) / (1.0 + c[j - 1])
    assert np.all(np.diff(p) < 0), "discount factors must decrease"
    return p


def forward_term_rates(p: np.ndarray, theta: float = config.THETA) -> np.ndarray:
    """R_0^j = (P_0(T_{j-1})/P_0(T_j) - 1)/theta_j for j = 1..N; index 0 is unused (NaN)."""
    r = np.full(len(p), np.nan)
    r[1:] = (p[:-1] / p[1:] - 1.0) / theta
    return r


def swap_quantities(p: np.ndarray, i_exp: int, j_end: int, theta: float = config.THETA) -> Dict[str, object]:
    """Forward swap rate S_0, annuity A_0 and sensitivities Pi_0^j, pi_j of the swap with
    expiry T_I and last payment T_J (paper Lemma 1 / recursion C^{I+1} = 1,
    C^{j+1} = (1 + theta_j R_0^j) C^j - theta_j S_0)."""
    r = forward_term_rates(p, theta)
    idx = np.arange(i_exp + 1, j_end + 1)
    annuity = theta * p[idx].sum()
    s0 = (p[i_exp] - p[j_end]) / annuity
    c = {i_exp + 1: 1.0}
    for j in range(i_exp + 1, j_end):
        c[j + 1] = (1.0 + theta * r[j]) * c[j] - theta * s0
    big_pi = {j: theta * p[j] * c[j] / annuity for j in idx}
    small_pi = {j: big_pi[j] * r[j] / s0 for j in idx}
    return {"S0": s0, "A0": annuity, "Pi": big_pi, "pi": small_pi, "R0": r}
